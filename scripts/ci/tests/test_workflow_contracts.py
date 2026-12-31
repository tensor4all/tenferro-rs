import fnmatch
import json
import os
import re
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

from scripts.ci.edit_noop_gate import EDIT_NOOP_RUN_PREFIX, is_noop_edit_run
from scripts.ci.review_gate_workflow import review_bot_workflow_text


ROOT = Path(__file__).resolve().parents[3]
CUDA_ARCHIVE_TEST_FILTER = (
    "-E 'not (test(eager_backend_capability_boundary) | "
    "test(execution_session_capability_cannot_project_or_escape_owner_borrow) | "
    "test(cuda_runtime_copy_into_1522_a100_destination_reuse_benchmark))'"
)


def read(path: str) -> str:
    text = (ROOT / path).read_text()
    if path == ".github/workflows/runpod-gpu-test.yml":
        # Existing execution contracts span the parent and its trusted callee.
        execution = (ROOT / ".github/workflows/runpod-gpu-execute.yml").read_text()
        index = text.index("  ci-gpu-gate:")
        runtime = (ROOT / ".github/workflows/runpod-gpu-runtime.yml").read_text()
        text = text[:index] + runtime[runtime.index("  prepare-runtime:"):] + execution[execution.index("  start-runpod:"):] + text[index:]
    return text


def job_block(text: str, job: str) -> str:
    """Return one job's YAML, so a permission can be asserted per job."""

    start = text.index(f"\n  {job}:\n") + 1
    following = re.search(r"\n  [a-z][a-z0-9-]*:\s*$", text[start:], re.MULTILINE)
    return text[start : start + following.start()] if following else text[start:]


def step_script(text: str, job: str, name: str) -> str:
    """Return the dedented `run:` body of one step, so a test can execute it."""

    lines = job_block(text, job).splitlines()
    start = next(index for index, line in enumerate(lines) if line.strip() == f"- name: {name}")
    run = next(index for index in range(start, len(lines)) if lines[index].strip() == "run: |")
    body: list[str] = []
    for line in lines[run + 1 :]:
        if line.strip() and not line.startswith(" " * 10):
            break
        body.append(line[10:])
    return "\n".join(body) + "\n"


def run_step(script: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    """Run one workflow step's script the way Actions does.

    GitHub executes a `run:` under `bash -e` with the step's `env:`. `python3` is
    stubbed so a test of the workflow never reaches the network; the gate's own
    decisions are unit-tested in test_edit_noop_gate.py.
    """

    with tempfile.TemporaryDirectory() as tmp:
        stub = Path(tmp) / "python3"
        stub.write_text('#!/bin/sh\necho "stub python3 $*"\n')
        stub.chmod(0o755)
        return subprocess.run(
            ["bash", "-e", "-c", script],
            cwd=ROOT,
            env={
                "PATH": f"{tmp}:{os.environ['PATH']}",
                "HOME": os.environ.get("HOME", "/tmp"),
                **env,
            },
            capture_output=True,
            text=True,
        )


# tenferro-rs#2996: a stacked PR whose base is retargeted to `main` is an
# `edited` pull_request event. A workflow triggered without `edited` starts no
# run at all for it, so the required contexts it publishes never exist at that
# head. Every job that can start on a pull_request must therefore turn away the
# `edited` events that carry no base change (title or body edits; a label change
# is `labeled`/`unlabeled`, not `edited`).
BASE_RETARGET_GUARD = (
    "github.event.action != 'edited' || github.event.changes.base != null"
)
SAME_REPOSITORY = "tensor4all/tenferro-rs"
FORK_REPOSITORY = "someone/tenferro-rs"


def event_block(text: str, event: str) -> str | None:
    """Return the indented body of one `on:` event, comment lines included."""

    start = text.index("\non:\n") + len("\non:\n")
    rest = text[start:]
    following = re.search(r"^(?![ \n]|#)", rest, re.MULTILINE)
    on_block = "\n" + (rest[: following.start()] if following else rest)
    marker = f"\n  {event}:\n"
    if marker not in on_block:
        return None
    body = on_block.split(marker, 1)[1]
    lines: list[str] = []
    for line in body.splitlines():
        if line.strip() and not line.startswith("    "):
            break
        lines.append(line)
    return "\n".join(lines)


def job_conditions(text: str) -> dict[str, str | None]:
    """Return every job's `if:` with folded block scalars rejoined."""

    body = text[text.index("\njobs:\n") + 1 :]
    heads = list(re.finditer(r"^  ([a-z][a-z0-9-]*):\s*$", body, re.MULTILINE))
    conditions: dict[str, str | None] = {}
    for index, head in enumerate(heads):
        end = heads[index + 1].start() if index + 1 < len(heads) else len(body)
        block = body[head.start() : end]
        match = re.search(r"^    if:[ \t]*(.*)$", block, re.MULTILINE)
        if match is None:
            conditions[head.group(1)] = None
            continue
        value = match.group(1).strip()
        if value in {">", ">-", ">+", "|", "|-", "|+"}:
            folded = []
            for line in block[match.end() :].splitlines():
                if not line.strip():
                    continue
                if not line.startswith("      "):
                    break
                folded.append(line.strip())
            value = " ".join(folded)
        conditions[head.group(1)] = value
    return conditions


def evaluate_expression(
    expression: str,
    action: str | None,
    base_changed: bool,
    *,
    fork: bool = False,
    event_name: str = "pull_request",
    title: str | None = "test PR",
) -> object:
    """Evaluate one `${{ }}` expression for a pull_request event.

    GitHub's `&&`/`||` return an operand, as Python's `and`/`or` do, so a value
    expression such as a concurrency group suffix evaluates to its string.
    """

    for token, value in (
        ("github.event.pull_request.head.repo.full_name",
         repr(FORK_REPOSITORY if fork else SAME_REPOSITORY)),
        ("github.event.pull_request.number", repr(3006)),
        ("github.event.pull_request.title", repr(title)),
        ("github.event.changes.base", repr("0" * 40) if base_changed else "None"),
        ("github.event.action", repr(action)),
        ("github.event_name", repr(event_name)),
        ("github.repository", repr(SAME_REPOSITORY)),
        ("github.workflow", repr("workflow")),
        ("github.ref", repr("refs/pull/3006/merge")),
        ("github.sha", repr("f" * 40)),
        ("always()", "True"),
        ("cancelled()", "False"),
        ("null", "None"),
    ):
        expression = expression.replace(token, value)
    expression = expression.replace("&&", " and ").replace("||", " or ")
    expression = re.sub(r"!(?!=)", " not ", expression)
    # The operands are the literals substituted above; nothing from the
    # workflow reaches the interpreter unevaluated (an unknown identifier
    # raises NameError and fails the test rather than passing silently).
    return eval(expression, {"__builtins__": {}}, {})


def evaluate_condition(
    condition: str, action: str, base_changed: bool, *, fork: bool = False
) -> bool:
    """Evaluate a job `if:` for one pull_request event, GitHub expression rules."""

    return bool(evaluate_expression(condition, action, base_changed, fork=fork))


def evaluate_template(
    template: str,
    action: str | None,
    base_changed: bool,
    *,
    fork: bool = False,
    event_name: str = "pull_request",
    title: str | None = "test PR",
) -> str:
    """Render a YAML value that interpolates `${{ }}` expressions."""

    return re.sub(
        r"\$\{\{(.*?)\}\}",
        lambda match: str(
            evaluate_expression(
                match.group(1),
                action,
                base_changed,
                fork=fork,
                event_name=event_name,
                title=title,
            )
        ),
        template,
    )


def concurrency_settings(text: str) -> tuple[str, str]:
    """Return a workflow's top-level concurrency `group` and `cancel-in-progress`."""

    block = text.split("\nconcurrency:\n", 1)[1]
    group = re.search(r"^  group: (.*)$", block, re.MULTILINE)
    cancel = re.search(r"^  cancel-in-progress: (.*)$", block, re.MULTILINE)
    assert group is not None and cancel is not None
    return group.group(1).strip(), cancel.group(1).strip()


class WorkflowContractTests(unittest.TestCase):
    # The one documented jammy exception (#2735): noble's mpich 4.2 links
    # libmpich against PMIx while its hydra `mpiexec` serves only PMI, so a
    # two-rank launch starts two singletons. Jammy's mpich 4.0 forms a real
    # world, so the MPICH arms of the `mpi` job (`upstream / MPICH` and, since the
    # native-handle runtime backend, `rt / MPICH`) stay on 22.04.
    JAMMY_MPI_ARM = "ci-pr-workspace-tests.yml"

    def test_linux_workflows_and_cuda_sources_use_ubuntu24(self) -> None:
        for workflow in (ROOT / ".github/workflows").glob("*.yml"):
            with self.subTest(workflow=workflow.name):
                text = workflow.read_text()
                in_mpi = (
                    job_block(text, "mpi").count("ubuntu-22.04")
                    if workflow.name == self.JAMMY_MPI_ARM
                    else 0
                )
                self.assertEqual(
                    text.count("ubuntu-22.04"),
                    in_mpi,
                    f"{workflow.name}: ubuntu-22.04 is allowed only in the "
                    "MPICH arm of the mpi job",
                )
                if workflow.name == self.JAMMY_MPI_ARM:
                    # One `os:` line per MPICH arm (upstream and rt) and the comment
                    # that records why.
                    self.assertEqual(in_mpi, 3)
                self.assertNotIn("ubuntu-latest", text)
                self.assertNotIn("ubuntu22", text)
        for name in ("install_cuda_runtime_tree.sh", "install_cuda_toolkit_hosted.sh",
                     "cuda_smoke_test.py"):
            with self.subTest(installer=name):
                text = (ROOT / "scripts/ci" / name).read_text()
                self.assertIn("/repos/ubuntu2404/", text)
                self.assertNotIn("ubuntu2204", text)
        legacy = read(".github/workflows/CI_gpu.yml").split("  cuda-run:", 1)[1]
        self.assertLess(legacy.index("Verify Ubuntu 24.04 GPU runner"),
                        legacy.index("actions/download-artifact"))

    def test_legacy_gpu_runner_requires_the_archive_os_baseline(self) -> None:
        workflow = read(".github/workflows/CI_gpu.yml")
        step = workflow.split("      - name: Verify Ubuntu 24.04 GPU runner\n", 1)[1]
        script = textwrap.dedent(step.split("        run: |\n", 1)[1].split("      - uses:", 1)[0])
        for version, expected in [("24.04", 0), ("22.04", 1)]:
            with self.subTest(version=version), tempfile.TemporaryDirectory() as directory:
                release = Path(directory) / "os-release"
                release.write_text(f'ID=ubuntu\nVERSION_ID="{version}"\n')
                result = subprocess.run(["bash", "-c", script.replace("/etc/os-release", str(release))],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, expected, result.stdout + result.stderr)

    def test_paid_lifecycle_alone_holds_global_queue(self) -> None:
        parent = (ROOT / ".github/workflows/runpod-gpu-test.yml").read_text()
        child = (ROOT / ".github/workflows/runpod-gpu-execute.yml").read_text()
        def shared_environment(workflow):
            block = workflow.split("\nenv:\n", 1)[1].split("\njobs:\n", 1)[0]
            return [line for line in block.splitlines()
                    if not line.lstrip().startswith(("#", "RUNPOD_IMAGE:"))]
        self.assertEqual(shared_environment(parent), shared_environment(child))
        self.assertNotIn("RUNPOD_IMAGE:", parent)
        self.assertNotIn("RUNPOD_IMAGE:", (ROOT / ".github/workflows/runpod-gpu-runtime.yml").read_text())
        # The parent only collapses repeated deliveries for one PR head (#2002);
        # it never joins the global paid queue and never cancels a running
        # preparation.
        parent_concurrency = parent.split("\nconcurrency:\n", 1)[1].split("\n\n", 1)[0]
        self.assertIn(
            "group: runpod-gpu-prepare-${{ github.event.workflow_run.head_sha || github.run_id }}",
            parent_concurrency,
        )
        self.assertIn("cancel-in-progress: false", parent_concurrency)
        self.assertNotIn("queue:", parent_concurrency)
        self.assertNotIn("refs/heads/main", parent_concurrency)
        self.assertIn("group: runpod-tenferro-gpu-refs/heads/main", child)
        self.assertIn("cancel-in-progress: false\n  queue: max", child)
        call = parent.split("  gpu-execution:", 1)[1].split("  ci-gpu-gate:", 1)[0]
        self.assertIn("needs: [authorize, runpod-contract, pre-runpod-gate, cuda-archive, gpu-runtime]", call)
        # Hosted preparation overlaps the lint wait; only the paid call waits
        # for pre-runpod-gate, and it also waits for the uploaded archive.
        archive = parent.split("\n  cuda-archive:\n", 1)[1].split("\n    if:", 1)[0]
        self.assertTrue(archive.endswith("      - runpod-contract"), archive)
        self.assertNotIn("pre-runpod-gate", archive.split("    needs:\n", 1)[1])
        runtime = parent.split("\n  gpu-runtime:\n", 1)[1].split("\n    if:", 1)[0]
        self.assertTrue(runtime.endswith("    needs: [authorize, runpod-contract]"), runtime)
        self.assertIn("uses: ./.github/workflows/runpod-gpu-execute.yml", call)
        self.assertIn("GPU_EXECUTION_RESULT: ${{ needs.gpu-execution.result }}", parent)
        self.assertIn('record_result "gpu-execution (including cleanup)"', parent)
        self.assertNotIn("workflow_dispatch:", child)
        self.assertIn("${GITHUB_REPOSITORY}/.github/workflows/runpod-gpu-test.yml@refs/heads/main", child)
        self.assertLess(child.index("Revalidate queued PR"), child.index("Create GitHub App token"))
        self.assertIn("    if: always()", child.split("  cleanup-runpod:", 1)[1])
        self.assertIn('::error::Could not confirm deletion of RunPod pod', child)
        self.assertNotIn("actions/cache/save", child)
        gpu = child.split("  run-gpu-tests:", 1)[1].split("  cleanup-runpod:", 1)[0]
        self.assertNotIn("secrets.", gpu)

    def test_queued_head_guard_rejects_stale_closed_and_unapproved_fork_prs(self) -> None:
        child = (ROOT / ".github/workflows/runpod-gpu-execute.yml").read_text()
        step = child.split("      - name: Revalidate queued PR before provisioning\n", 1)[1].split("      - name:", 1)[0]
        script = textwrap.dedent(step.split("        run: |\n", 1)[1])
        # A fork PR passes only when the parent approved it (FORK_PR=true), and
        # then still only at the approved head.
        for head, base, state, repo, fork, expected in (
            ("head", "base", "open", "tensor4all/tenferro-rs", "false", 0),
            ("new", "base", "open", "tensor4all/tenferro-rs", "false", 1),
            ("head", "new", "open", "tensor4all/tenferro-rs", "false", 1),
            ("head", "base", "closed", "tensor4all/tenferro-rs", "false", 1),
            ("head", "base", "open", "fork/tenferro-rs", "false", 1),
            ("head", "base", "open", "fork/tenferro-rs", "true", 0),
            ("new", "base", "open", "fork/tenferro-rs", "true", 1),
        ):
            with self.subTest(head=head, base=base, state=state, repo=repo, fork=fork), tempfile.TemporaryDirectory() as directory:
                env = dict(os.environ, GITHUB_REPOSITORY="tensor4all/tenferro-rs", PR_NUMBER="1", EXPECTED_HEAD="head", EXPECTED_BASE="base", FORK_PR=fork)
                env["PR_JSON"] = json.dumps({"state": state, "head": {"sha": head, "repo": {"full_name": repo}}, "base": {"sha": base}})
                result = subprocess.run(
                    ["bash", "-c", 'gh() { printf "%s\\n" "$PR_JSON"; };\n' + script.replace("/tmp/queued-pr.json", directory + "/pr.json")],
                    env=env, capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, expected, result.stderr)

    def test_fast_ci_uses_shared_policy_and_profiles(self) -> None:
        text = read(".github/workflows/ci.yml")
        self.assertIn("python3 scripts/ci/change_policy.py", text)
        self.assertIn("python3 scripts/ci/run_profile.py fmt", text)
        self.assertIn("python3 scripts/ci/run_profile.py coverage", text)
        self.assertIn("python3 scripts/ci/run_profile.py docs", text)
        self.assertIn("name: CI configuration checks", text)

    def test_macos_workspace_tests_run_in_parallel_with_linux(self) -> None:
        text = read(".github/workflows/ci-pr-workspace-tests.yml")
        start = text.index("  macos:")
        block = text[start:]
        self.assertIn("name: macOS workspace tests", block)
        self.assertIn("needs: changes", block)
        self.assertNotIn("needs: [changes, ci-gate]", block)
        self.assertIn("run_macos: ${{ steps.policy.outputs.run_macos }}", text)
        self.assertIn("'macos-15' || 'ubuntu-24.04'", block)
        self.assertIn("python3 scripts/ci/run_profile.py macos", block)
        self.assertIn("shared-key: macos-v1", block)
        self.assertNotIn("run_profile.py workspace-faer", block)
        self.assertIn("needs.changes.result == 'success'", block)
        self.assertIn("Change classification failed", block)
        self.assertNotIn("needs.ci-gate", block)
        self.assertNotIn("Linux workspace gate failed", block)

        fast = read(".github/workflows/ci.yml")
        self.assertNotIn("macOS-gated GPU type-check", fast)

    def test_coverage_installs_nextest(self) -> None:
        block = read(".github/workflows/ci.yml").split("\n  coverage:\n", 1)[1].split("\n  docs-site:\n", 1)[0]
        self.assertIn("tool: cargo-llvm-cov,nextest", block)

    def test_required_names_remain_stable(self) -> None:
        fast = read(".github/workflows/ci.yml")
        heavy = read(".github/workflows/ci-pr-workspace-tests.yml")
        for name in (
            "rustfmt",
            "clippy",
            "coverage",
            "docs-site",
        ):
            with self.subTest(name=name):
                self.assertIn(f"name: {name}", fast)
        self.assertIn("name: CI gate (PR workspace tests)", heavy)
        self.assertIn("name: macOS workspace tests", heavy)

    # Every workflow whose `pull_request` trigger is filtered by `branches:`
    # publishes contexts (required or not) that a PR head is expected to carry.
    # The list is exact on purpose: a new branch-filtered trigger has to be
    # reviewed for the base-retarget case (#2996).
    BRANCH_FILTERED_PULL_REQUEST_WORKFLOWS = (
        ".github/workflows/ci-pr-workspace-tests.yml",
        ".github/workflows/CI_gpu.yml",
        ".github/workflows/ci-one-route.yml",
    )
    # workflow -> the job the others need, the aggregate it feeds, and the jobs
    # that publish a required context and so must keep reporting a no-op.
    BASE_RETARGET_JOBS = {
        ".github/workflows/ci-pr-workspace-tests.yml": (
            "changes",
            "ci-gate",
            ("ci-gate", "macos"),
        ),
        # A title/body edit starts no `CI GPU gate` run; its skipped job gets a
        # distinct check name so it is never a `CI GPU gate` check.
        ".github/workflows/CI_gpu.yml": ("cuda-gate", "cuda-gate", ()),
        ".github/workflows/ci-one-route.yml": ("host", "host", ()),
    }
    # `ci-gate` and `macos` keep `always()` instead of disappearing
    # (docs/design/change-aware-ci.md: a required check always reports). On an
    # edit without a base change they must not report an unconditional success:
    # branch protection reads the latest run of a context, so that would turn a
    # failed or unfinished validation of the same head green (#3006 review).
    # They also must not conclude red on their own account: a body edit a minute
    # after the push found the real run's gate still queued and reported a
    # required failure while the push run was passing (#3016, #3021). The edit
    # branch therefore hands the verdict to the gate that mirrors the last real
    # run on the head, waiting for it while it has not published one yet.
    UNRELATED_EDIT_NOOP = (
        'if [ "${ACTION}" = edited ] && [ "${BASE_CHANGED}" != true ]; then'
    )
    EDIT_GATE_WAIT_SECONDS = 5400
    EDIT_GATE = (
        "exec python3 scripts/ci/edit_noop_gate.py "
        f"--wait-seconds {EDIT_GATE_WAIT_SECONDS} \\\n"
        '  --context "{name}"'
    )
    REQUIRED_CONTEXT_NAMES = {
        "ci-gate": "CI gate (PR workspace tests)",
        "macos": "macOS workspace tests",
    }

    def test_branch_filtered_pull_requests_run_on_a_base_retarget(self) -> None:
        """`edited` without `changes.base` starts no lane; with it, everything."""

        filtered = {
            str(path.relative_to(ROOT))
            for path in sorted((ROOT / ".github/workflows").glob("*.yml"))
            if (block := event_block(path.read_text(), "pull_request")) is not None
            and re.search(r"^    branches:", block, re.MULTILINE)
        }
        self.assertEqual(filtered, set(self.BRANCH_FILTERED_PULL_REQUEST_WORKFLOWS))

        for path in self.BRANCH_FILTERED_PULL_REQUEST_WORKFLOWS:
            text = read(path)
            entry, aggregate, always_reports = self.BASE_RETARGET_JOBS[path]

            with self.subTest(workflow=path, trigger="types"):
                types = re.search(
                    r"^    types: \[([^\]]*)\]",
                    event_block(text, "pull_request") or "",
                    re.MULTILINE,
                )
                self.assertIsNotNone(types, f"{path}: pull_request has no types list")
                assert types is not None
                self.assertEqual(
                    [value.strip() for value in types.group(1).split(",")],
                    ["opened", "synchronize", "reopened", "edited"],
                )

            conditions = job_conditions(text)

            with self.subTest(workflow=path, guard="every lane job"):
                guarded = 0
                for job, condition in conditions.items():
                    if condition is not None and (
                        "github.event_name == 'workflow_dispatch'" in condition
                        and "github.event_name != 'workflow_dispatch'" not in condition
                    ):
                        # A manual fallback never starts a pull_request run.
                        continue
                    if job in always_reports:
                        # A required context keeps reporting: it runs and takes
                        # the no-op branch there.
                        self.assertEqual(condition, "always()", f"{path}:{job}")
                        block = job_block(text, job)
                        self.assertIn(self.UNRELATED_EDIT_NOOP, block, f"{path}:{job}")
                        branch = block.split(self.UNRELATED_EDIT_NOOP, 1)[1]
                        branch = re.split(r"^\s*fi$", branch, maxsplit=1, flags=re.MULTILINE)[0]
                        self.assertEqual(
                            [line.strip() for line in branch.strip().splitlines()],
                            [
                                line.strip()
                                for line in self.EDIT_GATE.format(
                                    name=self.REQUIRED_CONTEXT_NAMES[job]
                                ).splitlines()
                            ],
                            f"{path}:{job}: an edit must mirror a real run, not exit 0",
                        )
                        # The gate's wait has to end inside the job's own
                        # timeout (GitHub's 360-minute default), or a spent
                        # budget is a cancelled job rather than the gate's message.
                        timeout = re.search(r"^    timeout-minutes: (\d+)$", block, re.MULTILINE)
                        if timeout is not None:
                            self.assertGreater(
                                int(timeout.group(1)),
                                self.EDIT_GATE_WAIT_SECONDS // 60,
                                f"{path}:{job}: the job timeout truncates the gate's wait",
                            )
                        self.assertIn("GH_TOKEN: ${{ github.token }}", block)
                        self.assertIn(
                            "HEAD_SHA: ${{ github.event.pull_request.head.sha }}", block
                        )
                        self.assertRegex(block, r"\n    permissions:\n      actions: read\n")
                        self.assertIn("sparse-checkout: scripts/ci/edit_noop_gate.py", block)
                        continue
                    guarded += 1
                    self.assertIsNotNone(condition, f"{path}:{job} has no job condition")
                    assert condition is not None
                    self.assertIn(BASE_RETARGET_GUARD, condition, f"{path}:{job}")
                self.assertGreaterEqual(guarded, 1)
                self.assertIn(entry, conditions)
                self.assertIn(aggregate, conditions)

            for action, base_changed, expected in (
                ("opened", False, True),
                ("synchronize", False, True),
                ("reopened", False, True),
                # A required context reports on an edit; a context that is not
                # required may skip it.
                ("edited", False, aggregate in always_reports),
                ("edited", True, True),
            ):
                with self.subTest(workflow=path, action=action, base_changed=base_changed):
                    for job in {aggregate, *always_reports}:
                        condition = conditions[job]
                        assert condition is not None
                        self.assertIs(
                            evaluate_condition(condition, action, base_changed),
                            expected,
                            f"{path}:{job}",
                        )

            with self.subTest(workflow=path, direction="edit starts no lane"):
                self.assertIs(
                    evaluate_condition(conditions[entry], "edited", False),
                    False,
                    f"{path}:{entry}",
                )
                for job, condition in conditions.items():
                    if condition is None or job in always_reports:
                        continue
                    self.assertIs(
                        evaluate_condition(condition, "edited", False), False, job
                    )

            with self.subTest(workflow=path, direction="base retarget reruns"):
                self.assertIs(
                    evaluate_condition(conditions[entry], "edited", True),
                    True,
                    f"{path}:{entry}",
                )
                for job, condition in conditions.items():
                    if condition is None:
                        continue
                    if job in ("ci-fork", "cuda-archive", "cuda-run", "cuda-gate-manual",
                               "pre-gpu-gate"):
                        # PR-independent jobs: the fork lane and manual fallbacks.
                        continue
                    self.assertIs(
                        evaluate_condition(condition, "edited", True), True, job
                    )

            with self.subTest(workflow=path, direction="fork PRs"):
                # `ci-fork` is the fork lane; it must start on a fork's real
                # events and on a base retarget, and never on a plain edit.
                for job, condition in conditions.items():
                    if condition is None or job in always_reports:
                        continue
                    self.assertIs(
                        evaluate_condition(condition, "edited", False, fork=True),
                        False,
                        f"{path}:{job} (fork)",
                    )
                if "ci-fork" in conditions:
                    fork_lane = conditions["ci-fork"]
                    assert fork_lane is not None
                    for action, base_changed, expected in (
                        ("synchronize", False, True),
                        ("edited", True, True),
                        ("edited", False, False),
                    ):
                        self.assertIs(
                            evaluate_condition(fork_lane, action, base_changed, fork=True),
                            expected,
                            f"{path}:ci-fork fork {action} base={base_changed}",
                        )
                        self.assertIs(
                            evaluate_condition(fork_lane, action, base_changed),
                            False,
                            f"{path}:ci-fork same-repo {action}",
                        )

            with self.subTest(workflow=path, invariant="an edit cancels no real run"):
                # A shared group with `cancel-in-progress` let a title/body edit
                # cancel the real run validating the same head (#3006 review).
                group, cancel = concurrency_settings(text)
                real_groups = {
                    evaluate_template(group, action, base_changed)
                    for action, base_changed in (
                        ("opened", False),
                        ("synchronize", False),
                        ("reopened", False),
                        ("edited", True),
                    )
                }
                self.assertEqual(len(real_groups), 1, f"{path}: {real_groups}")
                self.assertNotIn(
                    evaluate_template(group, "edited", False), real_groups, path
                )
                for action, base_changed, expected in (
                    ("opened", False, "true"),
                    ("synchronize", False, "true"),
                    ("reopened", False, "true"),
                    ("edited", True, "true"),
                    ("edited", False, "false"),
                ):
                    self.assertEqual(
                        evaluate_template(cancel, action, base_changed).lower(),
                        expected,
                        f"{path}: cancel-in-progress for {action} base={base_changed}",
                    )

            with self.subTest(workflow=path, context="names unchanged"):
                if path.endswith("CI_gpu.yml"):
                    gate_name = next(
                        line.split("name:", 1)[1].strip()
                        for line in job_block(text, "cuda-gate").splitlines()
                        if line.strip().startswith("name:")
                    )
                    for action, base_changed, event_name, expected in (
                        ("opened", False, "pull_request", "CI GPU gate"),
                        ("synchronize", False, "pull_request", "CI GPU gate"),
                        ("reopened", False, "pull_request", "CI GPU gate"),
                        ("edited", True, "pull_request", "CI GPU gate"),
                        ("edited", False, "pull_request", "CI GPU gate (not run)"),
                        (None, False, "workflow_dispatch", "CI GPU gate (not run)"),
                    ):
                        rendered = evaluate_template(
                            gate_name,
                            action,
                            base_changed,
                            event_name=event_name,
                        ).strip('"')
                        self.assertEqual(
                            rendered,
                            expected,
                            f"{path}:cuda-gate name for {event_name}/{action}/base={base_changed}",
                        )
                    continue
                if path.endswith("ci-one-route.yml"):
                    # Integration-branch host coverage, not a main required context.
                    continue
                for name in (
                    "CI gate (PR workspace tests)",
                    "macOS workspace tests",
                ):
                    self.assertIn(f"    name: {name}\n", text)

            if path.endswith("ci-pr-workspace-tests.yml"):
                with self.subTest(workflow=path, invariant="run-name tags only no-op edits"):
                    match = re.search(r'^run-name:\s*"(.*)"\s*$', text, re.MULTILINE)
                    self.assertIsNotNone(match, f"{path}: missing top-level run-name")
                    assert match is not None
                    run_name = match.group(1)
                    spoof_title = f"{EDIT_NOOP_RUN_PREFIX}spoof"
                    for event_name, action, base_changed, title, expected in (
                        ("pull_request", "edited", False, "fix: body", True),
                        ("pull_request", "edited", True, "fix: retarget", False),
                        ("pull_request", "edited", True, spoof_title, False),
                        ("pull_request", "opened", False, spoof_title, False),
                        ("pull_request", "synchronize", False, spoof_title, False),
                        ("pull_request", "reopened", False, spoof_title, False),
                        ("schedule", None, False, None, False),
                        ("workflow_dispatch", None, False, None, False),
                    ):
                        rendered = evaluate_template(
                            run_name,
                            action,
                            base_changed,
                            event_name=event_name,
                            title=title,
                        )
                        self.assertIs(
                            is_noop_edit_run({"display_title": rendered}),
                            expected,
                            f"{event_name}/{action}/base={base_changed}/{title!r} -> {rendered!r}",
                        )

    # The two jobs that publish a required context, and the step that decides
    # their disposition.
    REQUIRED_CONTEXT_STEPS = (
        ("ci-gate", "Require selected workspace and extension tests"),
        ("macos", "Report macOS disposition"),
    )
    # The environment of a run created by a title or body edit: its entry job was
    # skipped, so every lane result it needs is `skipped` and both contexts report
    # through the edit gate.
    EDIT_EVENT_ENV = {
        "ACTION": "edited",
        "BASE_CHANGED": "false",
        "CHANGE_RESULT": "skipped",
        "FORK_RESULT": "skipped",
        "MAINTAINER_RESULT": "skipped",
        "EXT_RESULT": "skipped",
        "API_RESULT": "skipped",
        "MPI_RESULT": "skipped",
        "RUN_WORKSPACE": "",
        "RUN_EXTENSIONS": "",
        "RUN_MACOS": "",
        "REASON": "no Rust change",
        "HEAD_SHA": "0" * 40,
    }

    def required_context_scripts(self) -> list[tuple[str, str, str]]:
        text = read(".github/workflows/ci-pr-workspace-tests.yml")
        return [
            (job, name, step_script(text, job, name))
            for job, name in self.REQUIRED_CONTEXT_STEPS
        ]

    def test_a_title_or_body_edit_never_reports_a_failed_context(self) -> None:
        """An edit run publishes the head's verdict, never a red of its own.

        Run 48213440419 (PR #3016, head 24c61fe2a) and run 48211193125 (PR #3021)
        were created by a body edit seconds into the real run for the same head;
        both required contexts concluded FAILURE because the real run's gate job
        had not been created yet, and both real runs then passed. The disposition
        steps therefore hand an edit to the mirroring gate instead of failing, and
        that gate waits for the real run rather than concluding red on a run in
        progress. A real event keeps failing closed when its classification job
        has no result.
        """

        steps = self.required_context_scripts()
        self.assertEqual([job for job, _, _ in steps], ["ci-gate", "macos"])
        for job, name, script in steps:
            with self.subTest(job=job, step=name, event="edit without a base change"):
                completed = run_step(script, self.EDIT_EVENT_ENV)
                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertIn("edit_noop_gate.py", completed.stdout)
                self.assertIn(self.REQUIRED_CONTEXT_NAMES[job], completed.stdout)

            with self.subTest(job=job, step=name, event="base retarget"):
                # `changes.base` is a real run: its lanes must report, and an
                # edit gate would hide a classification that never ran.
                completed = run_step(
                    script, {**self.EDIT_EVENT_ENV, "BASE_CHANGED": "true"}
                )
                self.assertNotEqual(completed.returncode, 0, completed.stdout)
                self.assertIn("Change classification failed", completed.stdout)
                self.assertNotIn("edit_noop_gate.py", completed.stdout)

            with self.subTest(job=job, step=name, event="synchronize, no lane result"):
                # The reported content event keeps failing closed: a real run
                # whose gate job has no result is a missing validation.
                completed = run_step(
                    script, {**self.EDIT_EVENT_ENV, "ACTION": "synchronize"}
                )
                self.assertNotEqual(completed.returncode, 0, completed.stdout)
                self.assertIn("Change classification failed", completed.stdout)

            with self.subTest(job=job, step=name, event="synchronize, lanes passed"):
                completed = run_step(
                    script,
                    {
                        **self.EDIT_EVENT_ENV,
                        "ACTION": "synchronize",
                        "CHANGE_RESULT": "success",
                        "FORK_RESULT": "success",
                        "MAINTAINER_RESULT": "skipped",
                        "EXT_RESULT": "success",
                        "API_RESULT": "success",
                        "MPI_RESULT": "success",
                        "RUN_WORKSPACE": "true",
                        "RUN_EXTENSIONS": "false",
                        "RUN_MACOS": "false",
                    },
                )
                self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_gpu_gates_start_after_lint_only(self) -> None:
        for path in (".github/workflows/CI_gpu.yml", ".github/workflows/runpod-gpu-test.yml"):
            with self.subTest(path=path):
                text = read(path)
                self.assertIn('const required = ["rustfmt", "clippy"];', text)
                self.assertNotIn('              "coverage",', text)
                self.assertNotIn('              "docs-site",', text)

    def test_fast_required_jobs_fail_if_policy_fails(self) -> None:
        text = read(".github/workflows/ci.yml")
        self.assertGreaterEqual(text.count("needs.policy.result"), 6)
        self.assertIn("Change classification failed", text)

    def test_oracle_replay_nightly_is_gated_by_recent_default_branch_commits(self) -> None:
        text = read(".github/workflows/oracle-replay-nightly.yml")
        self.assertIn("name: Oracle replay nightly", text)
        self.assertIn("schedule:", text)
        self.assertIn("workflow_dispatch:", text)
        self.assertIn("fetch-depth: 0", text)
        self.assertIn("git log --since=\"24 hours ago\"", text)
        self.assertIn("run_oracle=true", text)
        self.assertIn("run_oracle=false", text)
        self.assertIn("github.event.inputs.force == 'true'", text)
        self.assertIn("RUN_ORACLE_REPLAY=1", text)
        self.assertIn("ORACLE_REPLAY_JOBS", text)
        self.assertIn("oracle_replays_supported_db_cases_when_requested", text)
        self.assertIn(
            "Swatinem/rust-cache@e18b497796c12c097a38f9edb9d0641fb99eee32",
            text,
        )
        self.assertIn("prefix-key: v2-rust-oracle-replay-ubuntu24", text)
        self.assertIn("shared-key: oracle-replay-autodiff", text)
        self.assertIn("cache-all-crates: true", text)
        self.assertIn("cache-workspace-crates: true", text)
        self.assertIn("workspaces: . -> target", text)
        self.assertIn("save-if: ${{ github.ref == 'refs/heads/main' }}", text)
        self.assertIn("actions/upload-artifact@", text)
        self.assertIn("Oracle replay not required", text)

    def test_oracle_nightly_reports_through_the_tested_reporter(self) -> None:
        text = read(".github/workflows/oracle-replay-nightly.yml")
        # The reporting decision lives in the script; the workflow only hands it
        # the job results, so a skipped or cancelled run cannot look like a
        # successful replay.
        self.assertIn("bash scripts/ci/report_oracle_nightly.sh\n", text)
        reporter = job_block(text, "notify-failure")
        self.assertIn("RUN_ORACLE: ${{ needs.recent-commits.outputs.run_oracle }}", reporter)
        self.assertIn("RECENT_RESULT: ${{ needs.recent-commits.result }}", reporter)
        self.assertIn("REPLAY_RESULT: ${{ needs.oracle-replay.result }}", reporter)
        self.assertIn("gh run download", reporter)
        # Only a confirmed-absent artifact may be treated as "no log"; the run's
        # artifact list is checked first so other download failures stay fatal.
        self.assertIn("/actions/runs/${GITHUB_RUN_ID}/artifacts", reporter)
        # A stray ANSI-C quote after the command substitution made the artifact name
        # read as `oracle-replay-<id>$'`, so the log was never downloaded.
        self.assertNotIn(")$'", reporter)
        # Recovery compares commits with `git merge-base --is-ancestor`.
        self.assertIn("fetch-depth: 0", reporter)
        self.assertIn("if: always() && github.ref == 'refs/heads/main'", text)
        self.assertNotIn("pull_request_target", text)
        # `issues: write` belongs to the reporting job only; the replay keeps read.
        self.assertEqual(text.count("issues: write"), 1)
        self.assertIn("permissions:\n  contents: read\n", text)
        self.assertIn("issues: write", reporter)
        self.assertNotIn("issues: write", job_block(text, "oracle-replay"))
        self.assertNotIn("issues: write", job_block(text, "recent-commits"))

    def test_heavy_workflow_has_explicit_noop_matrix_and_gate_contract(self) -> None:
        text = read(".github/workflows/ci-pr-workspace-tests.yml")
        self.assertIn('"backend":"not-required"', text)
        self.assertIn("RUN_WORKSPACE", text)
        self.assertIn("RUN_EXTENSIONS", text)
        self.assertIn("Workspace tests not required", text)
        self.assertIn("python3 scripts/ci/run_profile.py", text)
        self.assertNotIn("grep -qE", text)
        self.assertIn(". -> ../target-${{ matrix.cfg.backend }}", text)
        # The cpu-faer backend also verifies the linear-algebra crate's artifacts,
        # in both Cargo layouts: ci/deps (before Cargo 1.100) and
        # ci/build/<package>/<hash>/out. The artifact is named after the lib target,
        # and colmat 0.34 kept `[lib] name = "colmat"` (t4a-faer <= 0.33 was
        # `faer`), so the check must name colmat.
        self.assertIn('crates="${crates} colmat"', text)
        self.assertNotIn('crates="${crates} faer"', text)
        self.assertIn('-path "${profile_dir}/deps/*"', text)
        self.assertIn('-path "${profile_dir}/build/*/*/out/*"', text)
        self.assertIn("strided_view strided_traits strided_perm", text)

    def test_nightly_release_workflow_runs_cpu_suite_with_release_profile(self) -> None:
        text = read(".github/workflows/nightly-release.yml")
        self.assertIn("name: Nightly release tests\n", text)
        self.assertIn("schedule:\n", text)
        self.assertIn('    - cron: "43 19 * * *"\n', text)
        self.assertIn("JST", text)
        self.assertIn("workflow_dispatch:", text)
        self.assertIn("timeout-minutes:", text)
        self.assertIn("python3 scripts/ci/check_build_env.py --workflow nightly-release.yml --job release-tests", text)
        self.assertIn("python3 scripts/ci/run_profile.py workspace-faer-release", text)
        self.assertIn("bash scripts/ci/report_nightly_release.sh\n", text)
        self.assertEqual(text.count("issues: write"), 1)
        self.assertIn("issues: write", job_block(text, "notify-failure"))
        self.assertNotIn("issues: write", job_block(text, "release-tests"))
        self.assertIn("if: always() && github.ref == 'refs/heads/main'", text)
        # The nightly start time is distinct from every other scheduled workflow.
        crons = []
        for workflow in (ROOT / ".github" / "workflows").glob("*.yml"):
            if workflow.name == "nightly-release.yml":
                continue
            crons += re.findall(r'cron: ["\']([^"\']+)["\']', workflow.read_text())
        self.assertNotIn("43 19 * * *", crons)

    def test_ci_config_installs_a_pinned_actionlint(self) -> None:
        text = read(".github/workflows/ci.yml")
        self.assertIn(
            "github.com/rhysd/actionlint/cmd/actionlint@v1.7.7", text
        )

    def test_ci_config_runs_the_repository_rules_review_tests(self) -> None:
        """The review gate's own unit tests must run in CI, not only locally.

        `scripts/repository-rules-review.py` decides every PR, and
        `scripts/test-repository-rules-review.py` is its only unit-level
        guard. Running it beside the waiver test puts both halves of the gate
        in the cheap `ci-config` lane: standard library only, no pod, no
        network.
        """

        text = read(".github/workflows/ci.yml")
        job = text[text.index("  ci-config:") :]
        command = "run: python3 scripts/test-repository-rules-review.py"
        self.assertIn(command, job)
        # The step must stay behind the same classifier gate as its
        # neighbours; unconditional would run on every push and every PR the
        # policy already excused.
        step = job[job.rindex("      - name: ", 0, job.index(command)) : job.index(command)]
        self.assertIn(
            "if: needs.policy.result == 'success' && "
            "needs.policy.outputs.run_ci_config == 'true'",
            step,
        )
        # The two Python/Node test suites are the gate's only guards; neither
        # may be dropped for the other.
        self.assertIn("run: node --test scripts/test-review-waiver.js", job)

    def test_changed_error_audit_jobs_fetch_base_history(self) -> None:
        job_header = re.compile(r"^  (?P<name>[A-Za-z0-9_-]+):\s*$", re.MULTILINE)
        audited_jobs: list[str] = []
        workflow_dir = ROOT / ".github" / "workflows"
        for path in sorted(workflow_dir.iterdir()):
            if path.suffix not in {".yml", ".yaml"}:
                continue
            text = path.read_text()
            matches = list(job_header.finditer(text))
            for index, match in enumerate(matches):
                end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
                block = text[match.start() : end]
                if "check-public-error-docs.py --changed-from" not in block:
                    continue
                job = f"{path.name}:{match.group('name')}"
                audited_jobs.append(job)
                self.assertIn("uses: actions/checkout@", block, job)
                self.assertRegex(block, r"(?m)^\s+fetch-depth:\s*0\s*$", job)

        self.assertTrue(audited_jobs, "no changed public-error audit job was found")

    def test_runpod_schema_preflight_precedes_archive(self) -> None:
        text = read(".github/workflows/runpod-gpu-test.yml")
        self.assertIn("runpod-contract:", text)
        self.assertIn("python3 -m scripts.ci.runpod_contract", text)
        archive = text.index("  cuda-archive:")
        preflight = text.index("  runpod-contract:")
        self.assertLess(preflight, archive)
        archive_block = text[archive : text.index("  start-runpod:")]
        self.assertIn("- runpod-contract", archive_block)

    def test_runpod_gpu_skip_uses_trusted_authorize_output(self) -> None:
        text = read(".github/workflows/runpod-gpu-test.yml")
        self.assertIn("gpu_required: ${{ steps.resolve_ref.outputs.run_gpu }}", text)
        self.assertIn("gh api --paginate", text)
        self.assertIn("python3 scripts/ci/change_policy.py", text)
        self.assertIn("GPU validation not required", text)
        self.assertIn("GPU_REQUIRED: ${{ needs.authorize.outputs.gpu_required }}", text)

    def test_runpod_gpu_skip_inspects_rust_comment_only_diffs(self) -> None:
        """The path list cannot prove a `.rs` change is rustdoc-only."""

        text = read(".github/workflows/runpod-gpu-test.yml")
        self.assertIn(
            'classify_pr_paths "${pr_number}" "${pr_base_sha}" "${pr_head_sha}"',
            text,
        )
        self.assertIn("--depth=100000", text)
        # A failed fetch must leave the path-only policy, which keeps the pod.
        self.assertIn("classifying by path only", text)
        execute = read(".github/workflows/runpod-gpu-execute.yml")
        self.assertIn("TARGET_BASE_SHA: ${{ inputs.target_base_sha }}", execute)
        self.assertIn(
            'policy_args+=(--base "${TARGET_BASE_SHA}" --head "${TARGET_HEAD_SHA}")',
            execute,
        )

    def test_runpod_authorization_uses_repository_roles(self) -> None:
        text = read(".github/workflows/runpod-gpu-test.yml")
        authorization = text[
            text.index("          check_permission() {") : text.index(
                "          classify_pr_paths() {"
            )
        ]
        self.assertIn("--jq .role_name", authorization)
        self.assertNotIn("--jq .permission", authorization)
        self.assertIn("admin|maintain)", authorization)
        self.assertEqual(
            re.findall(r'^[ \t]+check_permission "[^\n]+$', text, re.MULTILINE),
            [
                # A manual PR dispatch never checks the PR author: the
                # dispatching maintainer's approval of the head is the trust
                # decision, for a fork and a same-repo PR alike.
                '            check_permission "${GITHUB_ACTOR}" "Workflow actor"',
            ],
        )
        # workflow_run authorizes through the trust classifier (#2981).
        self.assertEqual(
            re.findall(r'^[ \t]+check_pr_trust "[^\n]+$', text, re.MULTILINE),
            [
                '              check_pr_trust "${pr_author}" "PR author"',
                '              check_pr_trust "${WORKFLOW_RUN_ACTOR}" "Source workflow actor"',
            ],
        )
        # A fork PR on workflow_run (#3007) is decided by org membership alone,
        # for the author and the triggering actor, and by no repository role.
        self.assertEqual(
            re.findall(r'^[ \t]+check_fork_member "[^\n]+$', text, re.MULTILINE),
            [
                '              check_fork_member "${pr_author}" "Fork PR author"',
                '              check_fork_member "${WORKFLOW_RUN_ACTOR}" "Source workflow actor"',
            ],
        )
        self.assertIn("scripts/ci/runpod_trust.py --org-member-only", text)
        self.assertNotIn("pull_request_target:", text)
        # The fork-repository rejection must match BEFORE any check_pr_trust
        # call site, so trust is never evaluated for a fork PR.
        fork_reject = text.index('if [ "${pr_head_repo}" != "${GITHUB_REPOSITORY}" ]; then')
        self.assertLess(fork_reject, text.index('check_pr_trust "${pr_author}"'))
        self.assertLess(fork_reject, text.index('check_pr_trust "${WORKFLOW_RUN_ACTOR}"'))
        manual = text[text.index('if [ "${MANUAL_PR_NUMBER}" -gt 0 ]; then') :]
        fork, same_repo = manual.split("              else\n", 1)
        same_repo = same_repo[: same_repo.index("refreshed_pr_json=")]
        for branch in (fork, same_repo):
            self.assertIn('"${pr_head_sha}" != "${MANUAL_APPROVED_HEAD_SHA}"', branch)
            self.assertIn("^[0-9a-f]{40}$", branch)

    def test_review_labels_are_authorized_by_repository_role(self) -> None:
        """Both review exemptions authorize a maintainer, never a bare label.

        The decision moved out of the two inline blocks and into
        `scripts/review-waiver.js` when the waiver was bound to the head sha
        (#89). The contract is unchanged in substance: the actor's repository
        role or association decides, both verifiers use the same decision, and
        nothing authorizes on a weaker field.

        The workflow is resolved by content (`review_bot_workflow_text`): the
        file was renamed out of `review_bot.yml` in #2877, and the audited
        contract follows the job, not the path.
        """

        workflow = review_bot_workflow_text()
        waiver = read("scripts/review-waiver.js")

        self.assertEqual(
            workflow.count("require(`${process.env.GITHUB_WORKSPACE}/scripts/review-waiver.js`)"),
            2,
            "both review-label verifiers must use the shared waiver decision",
        )
        self.assertIn(
            'await run({ github, core, context, labelName: process.env.REVIEW_WAIVE_LABEL });',
            workflow,
        )
        self.assertIn(
            'await run({ github, core, context, labelName: process.env.REVIEW_NO_LLM_LABEL });',
            workflow,
        )
        # The old inline allow-list is gone from the workflow; a label no longer
        # grants anything on its own.
        self.assertNotIn('const allowed = new Set(["admin", "maintain"]);', workflow)
        self.assertNotIn("allowed.has(data.permission)", waiver)
        # Authorization is by repository role, resolved through `role_name`.
        self.assertIn(
            'new Set(["OWNER", "MEMBER", "COLLABORATOR"])', waiver
        )
        # The sha binding is the fix; the set of people who may waive stays as it
        # was (admin/maintain). Widening it to `write` would be a policy change
        # riding along in a security patch, so the contract pins the narrow set.
        self.assertIn(
            'new Set(["admin", "maintain"])', waiver
        )
        self.assertNotIn('"write"]', waiver)
        self.assertIn("getCollaboratorPermissionLevel", waiver)
        self.assertIn(".role_name", waiver)
        self.assertNotIn("data.permission", waiver)

    def test_review_waiver_is_bound_to_the_head_sha(self) -> None:
        """A waiver names a commit; no timestamp may stand in for that."""

        waiver = read("scripts/review-waiver.js")

        self.assertIn("waive-review", waiver)
        self.assertIn("waiver-matches-head", waiver)
        self.assertIn("stale-waiver", waiver)
        self.assertIn("shorthand-waiver", waiver)
        self.assertIn("invalid-head", waiver)
        # `committed.created_at` never existed and `committer.date` is
        # author-controlled; neither may come back as a staleness signal. The
        # module names both only in the comment that records why.
        self.assertNotIn("listEventsForTimeline", waiver)
        self.assertNotIn("headUpdateTimes", waiver)
        self.assertNotIn("latestHeadUpdate", waiver)
        workflow = review_bot_workflow_text()
        self.assertNotIn("listEventsForTimeline", workflow)
        self.assertNotIn("latestHeadUpdate", workflow)
        self.assertNotIn("labelTime", workflow)

    def test_fork_prs_get_the_deterministic_review_verdict(self) -> None:
        """No review job may be gated on the author: none of them needs to be.

        `review-bot` is not an LLM job any more. The external LLM pass is
        permanently disabled (`--llm-skipped-reason`), so it checks out the base
        revision, fetches the PR head for the diff only, and runs the base tree's
        deterministic `--dry-run` review with no secret, exactly like
        `review-bot-no-llm`. Gating either job on `author_association` left every
        fork PR without a verdict and the required gate red by construction
        (#2510); the association read is what has to stay gone, not the job. The
        label conditions, the waiver job, and the gate's "all three skipped ->
        fail" safety net are what actually guard something.
        """

        workflow = review_bot_workflow_text()

        def job(name: str) -> str:
            start = workflow.index(f"\n  {name}:\n") + 1
            rest = workflow[start:]
            body = rest[rest.index("\n") :]
            later = re.search(r"^  [a-z][a-z0-9-]*:$", body, re.MULTILINE)
            return rest[: len(rest) - len(body) + later.start()] if later else rest

        # Neither review job may read the author, in its condition or anywhere else.
        for name in ("review-bot", "review-bot-no-llm"):
            with self.subTest(job=name):
                body = job(name)
                self.assertNotIn("author_association", body)
                self.assertNotIn("head.repo.full_name", body)
                self.assertIn(
                    "!contains(github.event.pull_request.labels.*.name, 'rules-review:waive')",
                    body,
                )
        self.assertIn(
            "contains(github.event.pull_request.labels.*.name, 'rules-review:no-llm')",
            job("review-bot"),
        )
        self.assertIn(
            "contains(github.event.pull_request.labels.*.name, 'rules-review:no-llm')",
            job("review-bot-no-llm"),
        )
        # The waiver stays a same-repository, maintainer-comment escape hatch.
        self.assertIn("'rules-review:waive'", job("review-bot-waived"))
        self.assertIn("head.repo.full_name", job("review-bot-waived"))
        # A regression that skips all three still fails loudly for a fork PR.
        self.assertIn("Fork PR with no review verdict", job("review-bot-gate"))

    def test_runpod_secret_stays_on_trusted_hosted_jobs(self) -> None:
        text = read(".github/workflows/runpod-gpu-test.yml")
        run_gpu = text[
            text.index("  run-gpu-tests:") : text.index("  cleanup-runpod:")
        ]
        self.assertNotIn("RUNPOD_API_KEY", run_gpu)
        self.assertIn("RUNPOD_API_KEY", text[text.index("  runpod-contract:") :])

    def test_runpod_creation_uses_status_aware_helper(self) -> None:
        text = read(".github/workflows/runpod-gpu-test.yml")
        create = text[
            text.index(
                "      - name: Provision cheapest compatible RunPod pod"
            ) : text.index("      - name: Delete pod if runner startup failed")
        ]
        self.assertIn("python3 -m scripts.ci.runpod_provision", create)
        self.assertNotIn("python3 scripts/ci/runpod_client.py", create)
        self.assertNotIn("for attempt in $(seq 1 5)", create)
        self.assertNotIn("curl -sS", create)

    def test_runpod_smoke_proof_gates_runner_registration(self) -> None:
        text = read(".github/workflows/runpod-gpu-test.yml")
        create = text[
            text.index(
                "      - name: Provision cheapest compatible RunPod pod"
            ) : text.index("      - name: Delete pod if runner startup failed")
        ]
        # The smoke proof must run inside the startup script BEFORE the
        # runner registers, and its script must be fetched at the trusted
        # default-branch SHA — never from a PR-controlled ref.
        smoke = create.index("cuda_smoke_test.py")
        runner = create.index("./run.sh --jitconfig")
        self.assertLess(smoke, runner)
        # The smoke script is embedded from the trusted checkout, never
        # fetched over the network from the pod (raw.githubusercontent is
        # rate-limited from datacenter IPs and its failure looked like a
        # startup timeout in live runs).
        self.assertIn("cat scripts/ci/cuda_smoke_test.py >> /tmp/runpod-startup.sh", create)
        self.assertNotIn("raw.githubusercontent.com", create)
        embed = create.index("cat > /tmp/cuda_smoke_test.py <<'EMBEDDED_SMOKE_PY'")
        self.assertLess(embed, create.index("env -u RUNNER_JIT_CONFIG python3 /tmp/cuda_smoke_test.py"))
        # The single credential that reaches the pod (the one-shot JIT
        # runner config) must be stripped from the smoke child's env.
        self.assertIn("env -u RUNNER_JIT_CONFIG python3 /tmp/cuda_smoke_test.py", create)
        # Debug switch: keep smoke-rejected pods for console-log triage.
        self.assertIn("PROVISION_KEEP_FAILED_PODS: ${{ inputs.keep_failed_pods || 'false' }}", create)
        # The stale fetch env must be fully gone: a leftover expansion under
        # set -u would abort every provision run before pod creation.
        whole = read(".github/workflows/runpod-gpu-test.yml")
        self.assertNotIn("SMOKE_SOURCE_URL", whole)
        # Debug retention must also gate the workflow-side deletion paths,
        # or the cleanup steps would delete the pod being inspected.
        delete_on_failure = whole[
            whole.index("      - name: Delete pod if runner startup failed") : whole.index(
                "      - name: Delete pod if runner startup failed"
            )
            + 400
        ]
        for condition in (
            "failure()",
            "steps.paid_path.outputs.run_paid_path != 'false'",
            "steps.create_pod.outputs.pod_id != ''",
            "inputs.keep_failed_pods != true",
        ):
            self.assertIn(condition, delete_on_failure)
        self.assertIn(
            "if: always() && (inputs.keep_failed_pods != true || needs.start-runpod.result == 'success')",
            whole,
        )
        # JIT configs are minted per candidate attempt inside the provision
        # loop; the workflow must not pre-mint a single shared config, and
        # run-gpu-tests must target the ACCEPTED attempt's label.
        text_full = read(".github/workflows/runpod-gpu-test.yml")
        self.assertNotIn("- name: Generate JIT runner config", text_full)
        self.assertNotIn("RUNNER_JIT_CONFIG: ${{", text_full)
        self.assertIn(
            "runner_label: ${{ steps.create_pod.outputs.runner_label }}",
            text_full,
        )
        self.assertIn("PROVISION_RUNNER_GROUP_ID:", create)
        # The official image supplies the runner and bootstrap tools. The same
        # CUDA launch proof must finish before that runner registers.
        self.assertIn('cd /home/runner', create)
        self.assertIn('exec sudo -E bash -lc "$BASH_EXECUTION_STRING"', create)
        self.assertLess(create.index('env -u RUNNER_JIT_CONFIG python3'),
                        create.index('exec ./run.sh --jitconfig'))
        self.assertIn('--pod-env "NVIDIA_VISIBLE_DEVICES=all"', create)
        self.assertIn('--pod-env "NVIDIA_DRIVER_CAPABILITIES=compute,utility"', create)
        whole_job = read(".github/workflows/runpod-gpu-test.yml")
        install = whole_job.index("      - name: Install pod-side execution dependencies")
        job_install = whole_job[
            install : whole_job.index("      - name: Checkout tenferro-rs", install)
        ]
        for package in ("zstd \\", "git \\", "jq \\", "binutils \\"):
            self.assertIn(package, job_install)
            self.assertNotIn(package, create)
        self.assertLess(
            install,
            whole_job.index("      - name: Restore CUDA/PJRT test archives"),
            "zstd must land before the cache restore step",
        )
        # The smoke's NVRTC-only install leaves a partial /usr/local tree;
        # the test job's runtime discovery must reject trees missing the
        # full library set instead of skipping the real runtime install.
        text = read(".github/workflows/runpod-gpu-test.yml")
        configure = text[
            text.index("      - name: Configure CUDA runtime libraries") : text.index(
                "      - name: Verify loaded NVRTC version"
            )
        ]
        self.assertIn("cuda_tree_has_runtime_libs", configure)
        for lib in ("libcublas.so", "libcusolver.so", "libcusparse.so", "libnvrtc.so", "libcufft.so"):
            self.assertIn(lib, configure)
        # Only the staged, driver-selected tree is accepted; partial native
        # NVRTC installations cannot bypass the completeness check.
        self.assertGreaterEqual(configure.count("cuda_tree_has_runtime_libs "), 1)
        self.assertNotIn("TENFERRO_REF", create)
        # Smoke parameters flow through non-secret pod env only.
        for pod_env in (
            "SMOKE_MIN_RUNTIME_VERSION=",
            "SMOKE_FULL_RUNTIME_VERSION=",
            "SMOKE_MIN_VRAM_GB=",
        ):
            self.assertIn(f'--pod-env "{pod_env}', create)
        self.assertNotIn('--pod-env "RUNPOD_API_KEY', create)

    def test_the_paid_workflow_decides_everything_in_one_step(self) -> None:
        """No workflow_call input decides the paid path.

        Measured: job-level `if`s in the called workflow never saw the caller's
        inputs (boolean and textual comparisons), and a skipped caller still
        scheduled these jobs. The decision therefore lives in one step that reads
        the PR's state, its labels, and the change classification.
        """

        execute = read(".github/workflows/runpod-gpu-execute.yml")
        self.assertIn("id: paid_path", execute)
        self.assertIn('echo "run_paid_path=false" >> "${GITHUB_OUTPUT}"', execute)
        self.assertIn("python3 scripts/ci/change_policy.py", execute)
        self.assertIn('paid_path_skipped: ${{ steps.paid_path.outputs.run_paid_path == \'false\' }}', execute)
        self.assertIn(
            "if: steps.paid_path.outputs.run_paid_path != 'false'", execute
        )
        self.assertIn(
            "if: needs.start-runpod.outputs.paid_path_skipped != 'true'", execute
        )
        # The ineffective plumbing is gone: no job-level input conditions, no
        # caller-side forwarding of them.
        self.assertNotIn("inputs.gpu_required", execute)
        self.assertNotIn("inputs.local_gpu_validation", execute)
        text = read(".github/workflows/runpod-gpu-test.yml")
        self.assertNotIn("gpu_required: ${{ needs.authorize.outputs.gpu_required }}", text)
        self.assertNotIn("local_gpu_validation: ${{ needs.authorize.outputs", text)
        # Merged or closed PRs must not spend either (that raced with the merge
        # in a live run).
        self.assertIn('if [ "${pr_state}" != "open" ]; then', execute)
        # A skipped decision must not leave a failing job behind: the PR
        # revalidation (which refuses merged PRs by design), the runner label,
        # and the App token only matter when we are actually spending.
        for step in (
            "      - name: Revalidate queued PR before provisioning",
            "      - name: Define runner label",
            "      - name: Create GitHub App token",
        ):
            block = execute[execute.index(step) : execute.index(step) + 400]
            self.assertIn("steps.paid_path.outputs.run_paid_path != 'false'", block, step)

    def test_merged_or_closed_pulls_do_not_provision_pods(self) -> None:
        """A gate run that completes after the merge must not pay for a pod."""

        text = read(".github/workflows/runpod-gpu-test.yml")
        self.assertIn('pr_state="$(jq -r \'.state\' <<<"${pr_json}")"', text)
        self.assertIn('if [ "${pr_state}" != "open" ]; then', text)
        self.assertIn("reason=pull request is ${pr_state}", text)
        # The state check has to come before the pull merge ref, which stops
        # existing once the PR is merged or closed.
        self.assertLess(
            text.index('pr_state="$(jq -r'), text.index("git/ref/pull/${pr_number}/merge")
        )

    def test_runpod_provision_is_bounded_and_price_ordered(self) -> None:
        config = json.loads(read("scripts/ci/runpod_config.json"))
        for key in (
            "catalog_url",
            "min_vram_gb",
            "max_price_candidates",
            "max_provision_attempts",
            "max_consecutive_startup_failures",
            "startup_timeout_seconds",
            "startup_poll_seconds",
        ):
            self.assertIn(key, config)
        self.assertGreaterEqual(config["max_provision_attempts"], 1)
        self.assertLessEqual(config["max_provision_attempts"], 8)
        # Live-priced candidates must never starve the reviewed static
        # fallback tiers out of the bounded attempt budget.
        self.assertGreaterEqual(
            config["max_provision_attempts"],
            config["max_price_candidates"] + len(config["gpu_tiers"]),
        )
        text = read(".github/workflows/runpod-gpu-test.yml")
        self.assertIn("gpu_cost_per_hr:", text)
        self.assertIn("RunPod hourly price:", text)
        self.assertIn("python3 -m scripts.ci.runpod_workflow_cost", text)
        self.assertIn("RunPod estimated paid cost:", read("scripts/ci/runpod_cost.py"))
        # The job timeout must contain the worst-case provision budget so
        # the loop reaches its explicit exhaustion error instead of being
        # cancelled mid-attempt (60s deletion + 300s setup margins).
        start_runpod = text[
            text.index("  start-runpod:") : text.index("  run-gpu-tests:")
        ]
        timeout = re.search(r"timeout-minutes: (\d+)", start_runpod)
        assert timeout is not None
        worst_case = config["max_provision_attempts"] * (
            config["create_deadline_seconds"]
            + config["startup_timeout_seconds"]
            + 60
        )
        self.assertGreaterEqual(int(timeout.group(1)) * 60, worst_case + 300)

    def test_runpod_selected_gpu_is_forwarded_and_logged(self) -> None:
        text = read(".github/workflows/runpod-gpu-test.yml")
        self.assertIn(
            "gpu_tier: ${{ steps.create_pod.outputs.gpu_tier }}", text
        )
        self.assertIn("needs.start-runpod.outputs.gpu_type_id", text)
        self.assertIn("needs.start-runpod.outputs.gpu_tier", text)
        self.assertIn("nvidia-smi --query-gpu=index,name", text)
        check_machine = text[
            text.index("      - name: Check machine") : text.index(
                "      - name: Select CUDA runtime for driver"
            )
        ]
        run_script = check_machine[check_machine.index("        run: |") :]
        self.assertNotIn("${{ needs.start-runpod.outputs", run_script)
        self.assertIn("${RUNPOD_GPU_TYPE_ID}", run_script)
        self.assertIn("${RUNPOD_GPU_TIER}", run_script)

    def test_runpod_rejected_gpu_still_reaches_cleanup(self) -> None:
        text = read(".github/workflows/runpod-gpu-test.yml")
        client = read("scripts/ci/runpod_client.py")
        main = client[client.index("def main()") :]
        self.assertIn("except AssignedGpuError as error:", main)
        self.assertIn("publish_cleanup_pod_id(", main)
        startup_cleanup = text[
            text.index("      - name: Delete pod if runner startup failed") :
            text.index("  run-gpu-tests:")
        ]
        self.assertIn("steps.create_pod.outputs.pod_id != ''", startup_cleanup)
        self.assertIn("POD_ID: ${{ steps.create_pod.outputs.pod_id }}", startup_cleanup)

    def test_runpod_cache_key_uses_content_not_ref_identity(self) -> None:
        text = read(".github/workflows/runpod-gpu-test.yml")
        key_line = next(
            line
            for line in text.splitlines()
            if 'key="cuda-pjrt-archive-' in line or 'key="cuda-archive-' in line
        )
        self.assertNotIn("TENFERRO_REF", key_line)
        self.assertIn("hashFiles(", key_line)
        # Material build inputs only (#1403): workflow YAML edits must not
        # invalidate the archive key, but everything executed from the
        # checkout during the build (scripts/ci/**, .cargo/**) MUST be
        # hashed so an artifact name match proves those inputs were
        # identical too.
        self.assertNotIn(".github/workflows", key_line)
        self.assertIn("rust${rustc_version}", key_line)
        for material in (
            "tenferro-rs/Cargo.lock",
            "tenferro-rs/**/Cargo.toml",
            "tenferro-rs/**/src/**",
            "tenferro-rs/**/tests/**",
            "tenferro-rs/**/examples/**",
            "tenferro-rs/**/benches/**",
            "tenferro-rs/**/build.rs",
            "tenferro-rs/scripts/ci/**",
            "tenferro-rs/.cargo/**",
            "tenferro-rs/rust-toolchain*",
        ):
            self.assertIn(material, key_line)

    def test_cuda_archives_use_cargo_ci_profile_not_release(self) -> None:
        for path in (
            ".github/workflows/runpod-gpu-test.yml",
            ".github/workflows/CI_gpu.yml",
        ):
            text = read(path)
            with self.subTest(path=path):
                self.assertIn("cargo nextest archive", text)
                self.assertEqual(text.count("--cargo-profile ci"), text.count("cargo nextest archive"))
                self.assertNotIn("nextest archive \\\n            --release", text)
                self.assertNotIn("nextest archive \\\n              --release", text)
                for match in re.finditer(r"cargo nextest archive[\s\S]{0,280}", text):
                    self.assertNotIn("--release", match.group(0))

    def test_gpu_archive_run_excludes_compile_only_trybuild_tests(self) -> None:
        # RunPod's exhaustive inventory is checked by test_gpu_test_partition.
        for path in (".github/workflows/CI_gpu.yml",):
            text = read(path)
            cuda_tests = text[
                text.index("      - name: Run CUDA tests from archive") :
                text.index("      - name: Run OpenXLA PJRT E2E tests from archive")
            ]
            filter_lines = [
                line.strip()
                for line in cuda_tests.splitlines()
                if line.strip().startswith("-E ")
            ]
            with self.subTest(path=path):
                self.assertEqual(filter_lines, [f"{CUDA_ARCHIVE_TEST_FILTER} \\"])

        for path in (
            "crates/tenferro-ad/tests/integration/eager_backend_capability_contract.rs",
            "crates/tenferro-gpu/tests/integration/session_contract.rs",
        ):
            source = read(path)
            with self.subTest(nextest_archive_guard=path):
                self.assertIn('var_os("NEXTEST")', source)
                self.assertNotIn('var("CARGO_NET_OFFLINE")', source)

    def test_pjrt_uses_hosted_archive_not_runpod_cargo(self) -> None:
        for path in (
            ".github/workflows/runpod-gpu-test.yml",
            ".github/workflows/CI_gpu.yml",
        ):
            text = read(path)
            with self.subTest(path=path):
                self.assertIn("PJRT_ARCHIVE:", text)
                self.assertIn("pjrt-tests.tar.zst", text)
                self.assertIn("-p tenferro-xla", text)
                self.assertIn("--features pjrt", text)
                self.assertIn("Build PJRT test archive", text)
                self.assertIn("Run OpenXLA PJRT E2E tests from archive", text)
                self.assertIn("--archive-file \"${PJRT_ARCHIVE}\"", text)
                if path.endswith("CI_gpu.yml"):
                    self.assertIn("-E 'test(pjrt_execution)'", text)
                else:
                    self.assertIn("gpu_test_partition.py --kind pjrt --lane gpu", text)
                self.assertNotIn("cargo test -p tenferro-xla", text)

    def test_runpod_cuda_runtime_adapts_without_lowering_cudarc_bindings(
        self,
    ) -> None:
        text = read(".github/workflows/runpod-gpu-test.yml")
        cargo = read("Cargo.toml")
        runpod_config = json.loads(read("scripts/ci/runpod_config.json"))
        workflow_cudarc = re.search(
            r'^  CUDARC_CUDA_VERSION: "(\d+)"$', text, re.MULTILINE
        )
        runtime = re.search(
            r'^  CUDA_RUNTIME_VERSION: "(\d+)\.(\d+)"$',
            text,
            re.MULTILINE,
        )
        minimum_runtime = re.search(
            r'^  CUDA_MIN_RUNTIME_VERSION: "(\d+)\.(\d+)"$',
            text,
            re.MULTILINE,
        )
        cargo_cudarc = re.search(
            r'^cudarc = \{[^\n]*features = \[[^\n]*"cuda-(\d+)"',
            cargo,
            re.MULTILINE,
        )
        self.assertIsNotNone(workflow_cudarc)
        self.assertIsNotNone(runtime)
        self.assertIsNotNone(minimum_runtime)
        self.assertIsNotNone(cargo_cudarc)
        assert workflow_cudarc is not None
        assert runtime is not None
        assert minimum_runtime is not None
        assert cargo_cudarc is not None
        encoded_runtime = (
            int(runtime.group(1)) * 1000 + int(runtime.group(2)) * 10
        )
        self.assertEqual(int(workflow_cudarc.group(1)), encoded_runtime)
        self.assertEqual(workflow_cudarc.group(1), cargo_cudarc.group(1))
        full_runtime = (int(runtime.group(1)), int(runtime.group(2)))
        minimum = (
            int(minimum_runtime.group(1)),
            int(minimum_runtime.group(2)),
        )
        self.assertEqual(minimum, (12, 6))
        configured_minimum = tuple(
            int(part) for part in runpod_config["min_cuda_version"].split(".")
        )
        self.assertEqual(configured_minimum, minimum)
        self.assertGreaterEqual(full_runtime, configured_minimum)
        self.assertNotIn("allowed_cuda_versions", runpod_config)
        self.assertIn("id: select_cuda_runtime", text)
        self.assertIn("Selected CUDA runtime:", text)
        self.assertIn("steps.select_cuda_runtime.outputs.runtime_version", text)
        self.assertIn("nvrtc.nvrtcVersion", text)
        self.assertIn("Loaded NVRTC version:", text)
        self.assertIn("if loaded < minimum:", text)
        self.assertIn("if loaded > driver:", text)
        self.assertIn("newer than driver", text)

    def test_manual_pr_recovery_is_authorized_and_head_stable(self) -> None:
        text = read(".github/workflows/runpod-gpu-test.yml")
        self.assertIn("pr_number:", text)
        self.assertIn("MANUAL_PR_NUMBER", text)
        self.assertIn(".state", text)
        self.assertIn(".head.repo.full_name", text)
        self.assertIn("refusing recovery", text)
        self.assertIn(
            "target_head_sha: ${{ steps.resolve_ref.outputs.target_head_sha }}",
            text,
        )
        gate = text[text.index("  ci-gpu-gate:") :]
        self.assertIn(
            "TARGET_HEAD_SHA: ${{ needs.authorize.outputs.target_head_sha }}",
            gate,
        )
        self.assertNotIn("WORKFLOW_RUN_PULL_REQUESTS", gate)

    def test_runpod_gate_only_runs_for_eligible_trigger(self) -> None:
        text = read(".github/workflows/runpod-gpu-test.yml")
        gate = text[text.index("  ci-gpu-gate:") :]
        condition = re.search(r"    if: >-\n(.*?)\n\n", gate, re.DOTALL)
        self.assertIsNotNone(condition)
        assert condition is not None
        expression = " ".join(condition.group(1).split())
        # Evaluate the actual workflow condition across upstream outcomes.
        # Failed authorization must still reach the aggregate failure check.
        for event in ("workflow_dispatch", "workflow_run"):
            for source in ("pull_request", "push"):
                for conclusion in ("success", "failure", "cancelled", "skipped"):
                    for status in ("in_progress", "completed"):
                        for cancelled in (False, True):
                            with self.subTest(
                                event=event, source=source,
                                conclusion=conclusion, status=status,
                                cancelled=cancelled,
                            ):
                                translated = expression
                                for key, value in {
                                    "github.event_name": event,
                                    "github.event.workflow_run.event": source,
                                    "github.event.workflow_run.conclusion": conclusion,
                                    "github.event.workflow_run.status": status,
                                    "always()": True,
                                    "cancelled()": cancelled,
                                }.items():
                                    translated = translated.replace(key, repr(value))
                                translated = translated.replace("&&", " and ")
                                translated = translated.replace("||", " or ")
                                translated = translated.replace("!", " not ")
                                actual = eval(translated, {"__builtins__": {}})
                                expected = not cancelled and (
                                    event == "workflow_dispatch"
                                    or (source == "pull_request" and status == "in_progress")
                                )
                                self.assertEqual(actual, expected)

    def test_runpod_workflow_is_cache_reader_only(self) -> None:
        """No job that builds PR code or runs on the pod may write caches (#1403)."""

        text = read(".github/workflows/runpod-gpu-test.yml")
        self.assertIn("types: [in_progress]", text)
        self.assertNotIn("types: [completed]", text)
        self.assertNotIn("uses: actions/cache@", text)
        self.assertNotIn("actions/cache/save", text)
        rust_cache_uses = text.count("Swatinem/rust-cache")
        self.assertEqual(
            len(re.findall(r"(?m)^\s+save-if: false$", text)), rust_cache_uses
        )
        top = text[: text.index("jobs:")]
        permissions = top[top.index("permissions:") :]
        permissions = permissions[: permissions.index("\n\n")]
        self.assertNotIn("write", permissions)
        # Only the trusted hosted lifecycle watcher and its caller ceiling may
        # cancel a workflow after deleting its pod, and the fork verdict job may
        # re-run the fork PR's gate; it builds nothing and checks out only its
        # helper. PR builds/pod jobs remain readers, including when inherited
        # through the reusable workflow.
        writers = {"gpu-execution", "setup-watchdog", "fork-pr-verdict"}
        for match in re.finditer(r"^  ([a-z][a-z0-9-]*):\n(.*?)(?=^  [a-z][a-z0-9-]*:|\Z)",
                                 text[text.index("jobs:"):], re.MULTILINE | re.DOTALL):
            for scope in re.findall(r"(?m)^      actions: (\S+)", match[2]):
                self.assertEqual(scope, "write" if match[1] in writers else "read")
        verdict = text[text.index("  fork-pr-verdict:") :]
        self.assertIn("sparse-checkout: scripts/ci/fork_gpu_gate.py", verdict)
        self.assertNotIn("secrets.", verdict)
        child = (ROOT / ".github/workflows/runpod-gpu-execute.yml").read_text()
        self.assertNotIn("write", child.split("\npermissions:\n")[1].split("\nenv:\n")[0])

    def test_cache_publish_is_default_branch_only(self) -> None:
        text = read(".github/workflows/ci-cache-publish.yml")
        triggers = text[text.index("on:") : text.index("concurrency:")]
        self.assertIn("push:", triggers)
        self.assertIn("branches: [main]", triggers)
        self.assertNotIn("pull_request", triggers)
        self.assertNotIn("workflow_run", triggers)
        # The writer must only build code from the trusted default branch:
        # its checkouts must not override the ref, and every job must refuse
        # to run when a workflow_dispatch selected a non-main ref.
        self.assertNotIn("ref:", text)
        self.assertIn("actions: write", text)
        job_count = len(re.findall(r"(?m)^  [a-z][a-z0-9-]*:$", text[text.index("jobs:") :]))
        self.assertEqual(
            text.count("if: github.ref == 'refs/heads/main'"), job_count
        )

    def test_archive_key_and_cache_ids_match_publisher_and_consumer(self) -> None:
        consumer = read(".github/workflows/runpod-gpu-test.yml")
        publisher = read(".github/workflows/ci-cache-publish.yml")

        def key_line(text: str) -> str:
            return next(
                line.strip()
                for line in text.splitlines()
                if 'key="cuda-pjrt-archive-' in line
            )

        self.assertEqual(key_line(consumer), key_line(publisher))
        for pair_line in (
            "prefix-key: v9-rust-cuda-pjrt-ci-ubuntu24-ptx",
            "shared-key: cuda-pjrt-ci-${{ env.CUDARC_CUDA_VERSION }}-ptx-${{ env.CUDA_RUNTIME_VERSION }}",
            "key: cutensor-${{ runner.os }}-x86_64-${{ env.CUTENSOR_VERSION }}-cuda12-runtime-v3",
        ):
            self.assertIn(pair_line, consumer)
            self.assertIn(pair_line, publisher)
        self.assertIn(
            "key: cuda-runtime-${{ runner.os }}-ubuntu24-x86_64-12.8-minimal-v9",
            consumer,
        )
        self.assertIn(
            "key: cuda-runtime-${{ runner.os }}-ubuntu24-x86_64-${{ matrix.cuda }}-minimal-v9",
            publisher,
        )
        for env_line in (
            '  CUDARC_CUDA_VERSION: "12080"',
            '  CUDA_MIN_RUNTIME_VERSION: "12.6"',
            '  CUDA_RUNTIME_VERSION: "12.8"',
            '  CUTENSOR_VERSION: "2.6.0.4"',
            "  TENFERRO_CI_CACHE_ROOT: /opt/tenferro-ci",
        ):
            self.assertIn(env_line, consumer)
            self.assertIn(env_line, publisher)

    def test_toolkit_cache_is_exact_and_main_written_only(self) -> None:
        parent = (ROOT / ".github/workflows/runpod-gpu-test.yml").read_text()
        publisher = read(".github/workflows/ci-cache-publish.yml")
        key = next(line.strip() for line in parent.splitlines() if "key: cuda-toolkit-" in line)
        self.assertIn(key, publisher)
        self.assertEqual(publisher.count(key), 2)
        self.assertIn("hashFiles('tenferro-rs/scripts/ci/install_cuda_toolkit_hosted.sh')", key)
        restore = parent.split("      - name: Restore trusted CUDA toolkit", 1)[1].split("      - name:", 1)[0]
        self.assertNotIn("restore-keys:", restore)
        self.assertNotIn("actions/cache/save", parent)
        helper = read("scripts/ci/install_cuda_toolkit_hosted.sh")
        self.assertIn('"${nvcc_bin}" --ptx -arch=sm_75', helper)
        self.assertIn("entry tenferro_toolkit_smoke", helper)

    def test_gpu_retry_reuses_immutable_artifact(self) -> None:
        text = read(".github/workflows/runpod-gpu-test.yml")
        archive_block = text[
            text.index("  cuda-archive:") : text.index("  start-runpod:")
        ]
        reuse = archive_block.index("find_archive_artifact.py")
        build = archive_block.index("Build CUDA test archive")
        self.assertLess(reuse, build)
        # Every build-path step is skipped on restore/reuse; nextest installation
        # is not a build step and is required to execute the restored archives.
        self.assertEqual(
            archive_block.count(
                "if: steps.cuda_archive_cache.outputs.cache-hit != 'true' && steps.archive_reuse.outputs.reused != 'true'"
            ),
            7,
        )
        self.assertIn(
            "name: ${{ steps.archive_key.outputs.artifact_name }}", archive_block
        )
        run_gpu = text[
            text.index("  run-gpu-tests:") : text.index("  cleanup-runpod:")
        ]
        self.assertIn(
            "pattern: ${{ inputs.archive_artifact_name }}-transfer-part*",
            run_gpu,
        )

    def test_archive_key_covers_the_test_inventory(self) -> None:
        """A reused archive is content-identical: the key hashes the partition and every test source."""

        text = read(".github/workflows/runpod-gpu-test.yml")
        key_line = next(
            line for line in text.splitlines() if 'key="cuda-pjrt-archive-' in line
        )
        for pattern in (
            "tenferro-rs/scripts/ci/**",
            "tenferro-rs/**/src/**",
            "tenferro-rs/**/tests/**",
        ):
            self.assertIn(pattern, key_line)

    def test_archive_key_hashes_every_embedded_markdown_input(self) -> None:
        """include_str! docs are compile-time inputs to archived binaries."""

        text = read(".github/workflows/runpod-gpu-test.yml")
        key_line = next(
            line for line in text.splitlines() if 'key="cuda-pjrt-archive-' in line
        )
        archive_patterns = re.findall(r"'([^']+)'", key_line)
        embeds: set[str] = set()
        for rust_file in (ROOT / "crates").rglob("*.rs"):
            source = rust_file.read_text()
            for match in re.finditer(
                r'include_(?:str|bytes)!\s*\(\s*"([^"]+\.md)"',
                source,
            ):
                quoted = match.group(1)
                embedded = (rust_file.parent / quoted).resolve()
                try:
                    repo_relative = embedded.relative_to(ROOT).as_posix()
                except ValueError:
                    self.fail(
                        f"{rust_file}: embedded path {quoted!r} resolves outside the repository"
                    )
                self.assertTrue(
                    embedded.is_file(),
                    f"{rust_file}: cannot resolve embedded path {quoted!r}",
                )
                embeds.add(repo_relative)
        self.assertTrue(embeds, "expected at least one embedded markdown input")
        for path in sorted(embeds):
            archive_path = f"tenferro-rs/{path}"
            self.assertTrue(
                any(
                    fnmatch.fnmatchcase(archive_path, pattern)
                    for pattern in archive_patterns
                ),
                f"embedded compile-time input {path} missing from archive key patterns",
            )

    def test_finder_only_trusts_default_branch_workflow_definitions(self) -> None:
        from scripts.ci.find_archive_artifact import (
            TRUSTED_PRODUCER_EVENTS,
            TRUSTED_WORKFLOW_PATHS,
        )

        self.assertNotIn("pull_request", TRUSTED_PRODUCER_EVENTS)
        self.assertNotIn("pull_request_target", TRUSTED_PRODUCER_EVENTS)
        for path in TRUSTED_WORKFLOW_PATHS:
            self.assertTrue((ROOT / path).is_file(), path)

    def test_actionlint_knows_the_organization_gpu_runner(self) -> None:
        config = read(".github/actionlint.yaml")
        self.assertIn("self-hosted-runner:", config)
        self.assertIn("- ubuntu-gpu", config)
        self.assertNotIn(
            "cache-workspace-crates", read(".github/workflows/CI_gpu.yml")
        )


if __name__ == "__main__":
    unittest.main()
