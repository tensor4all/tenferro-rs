"""The review gate is found by its content, and only by its content (#2877).

A gate whose resolution has not been exercised is not a gate: the fixtures below
prove that a rename still resolves, that a replacement registration counts, and
that every way the audited intent can disappear (no gate, the wrong trigger, two
files claiming the contract) is an error instead of a silent pass. The last test
runs the same resolution against this repository's real workflows.
"""

import tempfile
import unittest
from pathlib import Path

from scripts.ci.review_gate_workflow import (
    GATE_CONTEXT,
    REVIEW_JOB_KEYS,
    ReviewGateWorkflowError,
    gate_workflows,
    publishes_review_gate,
    review_bot_workflow,
    review_bot_workflow_text,
    triggers_on_pull_request_target,
    workflow_files,
)


TRIGGER = "on:\n  pull_request_target:\n    branches: [main]\n"


def contract_jobs(indent: str = "  ") -> str:
    return "".join(
        f"{indent}{job}:\n{indent}  runs-on: ubuntu-24.04\n" for job in REVIEW_JOB_KEYS
    )


def workflow(
    *,
    name: str = "review bot",
    trigger: str = TRIGGER,
    jobs: str | None = None,
    extra: str = "",
) -> str:
    """A minimal workflow that publishes the gate unless told otherwise."""

    body = jobs
    if body is None:
        body = contract_jobs() + f"  gate:\n    name: {GATE_CONTEXT}\n"
    return f"name: {name}\n{trigger}\njobs:\n{body}{extra}"


def gate_only_workflow() -> str:
    """A single-job registration, like the replacement added for #2877."""

    return (
        f"name: review bot (v2)\n{TRIGGER}\njobs:\n"
        f"  review-gate:\n    name: {GATE_CONTEXT}\n"
    )


class ReviewGateWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.workflow_dir = Path(self._directory.name) / "workflows"
        self.workflow_dir.mkdir()

    def write(self, name: str, text: str) -> Path:
        path = self.workflow_dir / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_a_rename_does_not_change_what_resolves(self) -> None:
        """The #2877 regression: `review_bot.yml` became `review-gate.yml`."""

        cases = {
            "review_bot.yml": workflow(),
            "review-gate.yml": workflow(),
            "some-future-name.yml": workflow(),
        }
        for name, text in cases.items():
            with self.subTest(name=name):
                for path in workflow_files(self.workflow_dir):
                    path.unlink()
                path = self.write(name, text)
                resolved, resolved_text = review_bot_workflow(self.workflow_dir)
                self.assertEqual(resolved, path)
                self.assertEqual(resolved_text, text)
                self.assertEqual(review_bot_workflow_text(self.workflow_dir), text)

    def test_a_replacement_registration_counts_as_a_gate(self) -> None:
        contract = self.write("review-gate.yml", workflow())
        self.write("review-gate-2.yml", gate_only_workflow())

        self.assertEqual(
            sorted(path.name for path, _text in gate_workflows(self.workflow_dir)),
            ["review-gate-2.yml", "review-gate.yml"],
        )
        # Only the file that declares the audited jobs carries the contract.
        self.assertEqual(review_bot_workflow(self.workflow_dir)[0], contract)

    def test_no_gate_at_all_is_an_error(self) -> None:
        self.write("ci.yml", "name: CI\non:\n  push:\n")

        with self.assertRaisesRegex(ReviewGateWorkflowError, "no workflow"):
            gate_workflows(self.workflow_dir)

    def test_a_gate_off_pull_request_target_is_an_error(self) -> None:
        self.write(
            "review-gate.yml",
            workflow(trigger="on:\n  pull_request:\n    branches: [main]\n"),
        )

        with self.assertRaisesRegex(ReviewGateWorkflowError, "pull_request_target"):
            gate_workflows(self.workflow_dir)

    def test_a_contract_with_two_owners_is_an_error(self) -> None:
        self.write("review-gate.yml", workflow())
        self.write("review-gate-2.yml", workflow(name="review bot (copy)"))

        with self.assertRaisesRegex(ReviewGateWorkflowError, "exactly one"):
            review_bot_workflow(self.workflow_dir)

    def test_a_replacement_registration_alone_loses_the_contract(self) -> None:
        """The frozen replacement must not be accepted as the audited contract.

        It publishes the required context from a single job, so resolving it as
        *the* review-bot workflow would drop every per-job assertion (the three
        review jobs, the waiver verifiers, the fork-PR safety net) while still
        reporting green. That has to be an error.
        """

        self.write("review-gate-2.yml", gate_only_workflow())

        self.assertEqual(len(gate_workflows(self.workflow_dir)), 1)
        with self.assertRaisesRegex(ReviewGateWorkflowError, "exactly one"):
            review_bot_workflow(self.workflow_dir)

    def test_the_gate_context_must_be_a_job_name(self) -> None:
        # A workflow display name is not a job display name: nothing publishes
        # the required context, so this must not resolve as a gate.
        self.assertFalse(
            publishes_review_gate(f"name: {GATE_CONTEXT}\non:\n  push:\n")
        )
        self.assertFalse(publishes_review_gate("name: review bot\non:\n  push:\n"))

    def test_the_trigger_must_be_a_real_key_not_a_comment(self) -> None:
        commented = (
            "name: review bot\non:\n  # pull_request_target:\n  push:\n"
            "jobs:\n  review-gate:\n    name: " + GATE_CONTEXT + "\n"
        )
        self.assertFalse(triggers_on_pull_request_target(commented))
        self.assertTrue(triggers_on_pull_request_target(workflow()))
        # A mention outside the `on:` block is not a trigger either.
        self.assertFalse(
            triggers_on_pull_request_target(
                "name: x\non:\n  push:\n\n# pull_request_target:\n"
            )
        )

    def test_this_repository_keeps_the_audited_gate(self) -> None:
        gates = gate_workflows()
        resolved, text = review_bot_workflow()

        self.assertIn(resolved, [path for path, _text in gates])
        self.assertIn(f"name: {GATE_CONTEXT}", text)
        self.assertTrue(triggers_on_pull_request_target(text))
        for job in REVIEW_JOB_KEYS:
            self.assertRegex(text, rf"(?m)^[ \t]+{job}:[ \t]*$")
        # Every registration of the required context runs from the trusted base
        # revision, executes the base tree's deterministic review with --dry-run,
        # and reads no model provider secret.
        for path, gate_text in gates:
            with self.subTest(workflow=path.name):
                self.assertTrue(triggers_on_pull_request_target(gate_text))
                self.assertIn("scripts/repository-rules-review.py", gate_text)
                self.assertIn("--dry-run", gate_text)
                self.assertNotIn("DEEPSEEK_API_KEY", gate_text)


if __name__ == "__main__":
    unittest.main()
