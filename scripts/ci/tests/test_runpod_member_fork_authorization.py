"""Run the RunPod `authorize` step for an automatic fork PR run (#3007).

The real `Check actor and PR source are allowed` script runs on a `workflow_run`
event with a stub `gh` executable on PATH (the script and `runpod_trust.py`
both call `gh api`). The stub serves the PR, the PR lookup by head SHA and
`orgs/tensor4all/members/{login}` (204 member, HTTP 404 otherwise, HTTP 403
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

GH = r'''#!/usr/bin/env python3
import json, os, subprocess, sys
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
elif "/commits/" in path and path.endswith("/pulls"):
    emit(state["by_head"])
elif path.endswith("/merge"):
    emit({"object": {"sha": "f" * 40}})
elif "/pulls/" in path:
    emit(state["pr"])
else:
    sys.exit(f"unexpected gh call: {rest}")
'''


def authorize_script(text: str) -> str:
    body = text.split("      - name: Check actor and PR source are allowed\n", 1)[1]
    body = body.split("\n  runpod-contract:\n", 1)[0]
    return textwrap.dedent(body.split("        run: |\n", 1)[1])


def pr(author="alice", repo=FORK, head=HEAD):
    return {
        "number": 3100,
        "state": "open",
        "user": {"login": author},
        "head": {"sha": head, "repo": {"full_name": repo}},
        "base": {"sha": BASE},
    }


def run_authorize(*, members, roles=None, actor="alice", pull=None, by_head=None):
    pull = pull or pr()
    state = {
        "members": members,
        "roles": roles or {},
        "pr": pull,
        "by_head": [pull] if by_head is None else by_head,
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
            "WORKFLOW_RUN_PULL_REQUESTS": "[]",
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
        result, outputs, log = run_authorize(members={"alice": 204})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(outputs["fork_pr"], "true")
        self.assertEqual(outputs["tenferro_ref"], HEAD)
        self.assertEqual(outputs["target_head_sha"], HEAD)
        self.assertNotIn("target_base_sha", outputs)
        self.assertEqual(outputs["pr_number"], "3100")
        self.assertEqual(outputs["run_gpu"], "true")
        self.assertIn("orgs/tensor4all/members/alice", log)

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
            ("head_mismatch", dict(pull=pr(head="d" * 40))),
            ("empty_by_head", dict(by_head=[])),
            ("two_open_prs_same_head", dict(by_head=[pr(), {**pr(), "number": 3101}])),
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


def run_recheck(*, event, members, roles=None, actor="maintainer", workflow_run_actor="alice"):
    child = (ROOT / ".github/workflows/runpod-gpu-execute.yml").read_text()
    step = child.split("      - name: Re-check fork PR authorization before provisioning\n", 1)[1]
    script = textwrap.dedent(step.split("        run: |\n", 1)[1].split("\n      - name:", 1)[0])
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
            "ORG_NAME": "tensor4all",
            "PR_NUMBER": "3100",
            "EVENT_NAME": event,
            "DISPATCH_ACTOR": actor,
            "WORKFLOW_RUN_ACTOR": workflow_run_actor,
        }
        return subprocess.run(
            ["bash", "-c", script], cwd=ROOT, env=env, text=True, capture_output=True, check=False
        )


class PaidLaneRecheckTests(unittest.TestCase):
    """runpod-gpu-execute.yml repeats the decision from the API before spending."""

    def test_member_author_and_actor_pass_the_recheck_on_workflow_run(self) -> None:
        self.assertEqual(
            run_recheck(
                event="workflow_run",
                members={"alice": 204, "bob": 204},
                workflow_run_actor="bob",
            ).returncode,
            0,
        )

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

    def test_a_maintainer_dispatch_passes_and_a_writer_dispatch_is_refused(self) -> None:
        ok = run_recheck(event="workflow_dispatch", members={}, roles={"maintainer": "maintain"})
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
        bad = run_recheck(event="workflow_dispatch", members={}, roles={"maintainer": "write"})
        self.assertNotEqual(bad.returncode, 0)

    def test_any_other_event_is_refused(self) -> None:
        self.assertNotEqual(run_recheck(event="push", members={"alice": 204}).returncode, 0)


if __name__ == "__main__":
    unittest.main()
