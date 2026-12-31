import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.ci import rocm_device_record as recorder

PASSING = (
    "        PASS [   0.393s] ( 1/11) tenferro-gpu::rocm_engine one\n"
    "        PASS [   0.060s] ( 2/11) tenferro-gpu::rocm_engine two\n"
    "        PASS [   0.099s] ( 3/11) tenferro-gpu::rocm_engine three\n"
    "        PASS [   0.088s] ( 4/11) tenferro-gpu::rocm_engine four\n"
    "        PASS [   0.004s] ( 5/11) tenferro-gpu::rocm_engine five\n"
    "        PASS [   0.067s] ( 6/11) tenferro-gpu::rocm_engine six\n"
    "        PASS [   0.123s] ( 7/11) tenferro-gpu::rocm_engine seven\n"
    "        PASS [   0.108s] ( 8/11) tenferro-gpu::rocm_engine eight\n"
    "        PASS [   0.006s] ( 9/11) tenferro-gpu::rocm_engine nine\n"
    "        PASS [   0.005s] (10/11) tenferro-gpu::rocm_engine ten\n"
    "        PASS [   1.765s] (11/11) tenferro-gpu::rocm_engine eleven\n"
    "     Summary [   2.898s] 11 tests run: 11 passed, 0 skipped\n"
)


class RocmDeviceRecordTests(unittest.TestCase):
    def test_summary_counts_are_parsed(self):
        summary = recorder.parse_summary("PASS x\n" + PASSING)
        self.assertEqual(summary["run"], 11)
        self.assertEqual(summary["passed"], 11)
        self.assertEqual(summary["skipped"], 0)
        self.assertEqual(recorder.summary_problems(summary), [])

    def test_a_vacuous_or_red_summary_is_a_problem(self):
        cases = {
            "": "no nextest summary line",
            "     Summary [   0.010s] 0 tests run: 0 passed, 11 skipped\n": "no test ran",
            "     Summary [   0.900s] 1 test run: 1 passed, 4 skipped\n": "4 skipped",
            "     Summary [   3.000s] 11 tests run: 10 passed, 1 failed, 0 skipped\n": "10 of 11 passed",
        }
        for output, expected in cases.items():
            with self.subTest(output=output):
                problems = recorder.summary_problems(recorder.parse_summary(output))
                self.assertTrue(any(expected in p for p in problems), problems)

    def test_per_test_lines_are_recorded_without_scraping_build_env_from_child_output(self):
        output = PASSING
        tests = recorder.parse_test_results(output)
        self.assertEqual(len(tests), 11)
        self.assertEqual(tests[0], {"status": "passed", "duration": "0.393s", "binary": "tenferro-gpu::rocm_engine", "name": "one"})
        self.assertEqual(recorder.parse_test_results("        FAIL [   0.1s] ( 1/1) a::b c")[0]["status"], "failed")
        self.assertNotIn("build-env guard", output)
        with patch.object(recorder, "isa_flag_errors", return_value=[]) as check:
            build_env = recorder.build_env_result()
        self.assertEqual(build_env, {"lane": "rocm_device_record.py/rocm-device", "passed": True, "errors": []})
        self.assertEqual(check.call_args.args[1], "rocm_device_record.py/rocm-device")

    def test_build_env_errors_are_recorded_and_fail_the_run(self):
        with patch.object(recorder, "isa_flag_errors", return_value=["rocm_device_record.py/rocm-device: RUSTFLAGS contains target-cpu/target-feature; unset it"]):
            build_env = recorder.build_env_result()
        self.assertFalse(build_env["passed"])
        self.assertEqual(len(build_env["errors"]), 1)
        code, record = self._record(
            f"print({PASSING!r})",
            env_patch={"CARGO_ENCODED_RUSTFLAGS": "-C\x1ftarget-cpu=native"},
            real_build_env=True,
        )
        self.assertEqual(code, 1)
        self.assertFalse(record["passed"])
        self.assertFalse(record["check_build_env"]["passed"])
        self.assertTrue(any("build-env guard failed" in p for p in record["problems"]))

    def test_gfx_target_accepts_both_rocm_machines_and_rejects_others(self):
        self.assertEqual(recorder.gfx_target({"gfx_targets": ["gfx1150"]}), "gfx1150")
        self.assertEqual(recorder.gfx_target({"gfx_targets": ["gfx1151"]}), "gfx1151")
        self.assertIsNone(recorder.gfx_target({"gfx_targets": []}))
        self.assertIsNone(recorder.gfx_target({"gfx_targets": ["gfx1150", "gfx1151"]}))

    def test_only_rocm_objects_from_the_loader_trace_are_kept(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "ld.101").write_text(
                "     101:\tcalling init: /nonexistent/lib/libc.so.6\n"
                "     101:\tcalling init: /nonexistent/rocm-7.2.1/lib/librocblas.so.5\n"
            )
            Path(directory, "ld.102").write_text(
                "     102:\tcalling init: /nonexistent/hiptensor-0ce76be/lib/libhiptensor.so.1\n"
                "     102:\tcalling init: /nonexistent/rocm-7.2.1/lib/librocblas.so.5\n"
            )
            paths = [lib["realpath"] for lib in recorder.opened_libraries(Path(directory))]
        self.assertEqual(
            paths,
            ["/nonexistent/hiptensor-0ce76be/lib/libhiptensor.so.1", "/nonexistent/rocm-7.2.1/lib/librocblas.so.5"],
        )

    def _record(self, script, env_patch=None, real_build_env=False):
        environment = {k: v for k, v in os.environ.items() if "RUSTFLAGS" not in k.upper()}
        if env_patch:
            environment.update(env_patch)
        patches = [
            patch.object(recorder, "device_description", return_value={"gfx_targets": ["gfx1150"]}),
            patch("sys.stdout"),
            patch.dict(os.environ, environment, clear=True),
        ]
        if not real_build_env:
            patches.append(patch.object(recorder, "isa_flag_errors", return_value=[]))
        from contextlib import ExitStack

        with ExitStack() as stack, tempfile.TemporaryDirectory() as directory:
            for active in patches:
                stack.enter_context(active)
            output = Path(directory, "record.json")
            code = recorder.main(["--output", str(output), "--", sys.executable, "-c", script])
            return code, json.loads(output.read_text())

    def test_record_is_written_for_a_passing_run(self):
        with patch.object(recorder, "worktree_dirty", return_value=False), patch.dict(
            os.environ, {"ROCM_DEVICE_CLEAN_CLONE": "1"}
        ):
            code, record = self._record(f"print({PASSING!r})")
        self.assertEqual(code, 0)
        self.assertTrue(record["passed"])
        self.assertEqual(record["gfx_target"], "gfx1150")
        self.assertEqual(record["nextest_summary"]["run"], 11)
        self.assertEqual(len(record["tests"]), 11)
        self.assertEqual(record["check_build_env"], {"lane": "rocm_device_record.py/rocm-device", "passed": True, "errors": []})
        self.assertEqual(record["device"], {"gfx_targets": ["gfx1150"]})
        self.assertIn("head_sha", record)
        self.assertTrue(record["clean_clone"])

    def test_clean_clone_requires_both_a_clean_tree_and_the_job_marker(self):
        with patch.dict(os.environ, {"ROCM_DEVICE_CLEAN_CLONE": "0"}):
            _, record = self._record(f"print({PASSING!r})")
        self.assertFalse(record["clean_clone"])
        with patch.object(recorder, "worktree_dirty", return_value=True), patch.dict(
            os.environ, {"ROCM_DEVICE_CLEAN_CLONE": "1"}
        ):
            _, record = self._record(f"print({PASSING!r})")
        self.assertTrue(record["worktree_dirty"])
        self.assertFalse(record["clean_clone"])

    def test_gfx1151_is_accepted_and_recorded(self):
        with patch.object(recorder, "device_description", return_value={"gfx_targets": ["gfx1151"]}), patch("sys.stdout"), patch.object(
            recorder, "isa_flag_errors", return_value=[]
        ):
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory, "record.json")
                code = recorder.main(["--output", str(output), "--", sys.executable, "-c", f"print({PASSING!r})"])
                record = json.loads(output.read_text())
        self.assertEqual(code, 0)
        self.assertEqual(record["gfx_target"], "gfx1151")
        self.assertTrue(record["passed"])

    def test_record_is_written_and_the_run_fails_when_the_command_fails(self):
        code, record = self._record(f"import sys; print({PASSING!r}); sys.exit(100)")
        self.assertEqual(code, 1)
        self.assertFalse(record["passed"])
        self.assertEqual(record["problems"][0], "command exited with 100")

    def test_missing_test_lines_are_problems(self):
        output = (
            "     Summary [   0.010s] 1 tests run: 1 passed, 0 skipped\n"
        )
        code, record = self._record(f"print({output!r})")
        self.assertEqual(code, 1)
        self.assertIn("no per-test result lines in the output", record["problems"])


if __name__ == "__main__":
    unittest.main()
