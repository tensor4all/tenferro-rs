from pathlib import Path
import contextlib
import io
import json
import os
import subprocess
import tempfile
import tomllib
import unittest
from unittest.mock import patch

from scripts.ci.gpu_test_partition import (
    FAILURE_TAIL_LINES,
    failure_names,
    filter_expression,
    main,
    read_partition,
    record_paths,
    report,
    source_tree,
    validate_inventory,
)

ROOT = Path(__file__).resolve().parents[3]
UNKNOWN = " (archive key unknown, checkout revision unknown)"


class FakeProcess:
    def __init__(self, output="", code=0):
        self.stdout = io.StringIO(output)
        self._code = code

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def wait(self):
        return self._code


class GpuTestPartitionTests(unittest.TestCase):
    def setUp(self):
        self.partition = {("crate", "host_case"): "host", ("crate", "device_case"): "gpu"}
        self.inventory = {
            "test-count": 2,
            "rust-suites": {"crate": {"testcases": {"host_case": {}, "device_case": {}}}},
        }

    def inventory_of(self, names, binary="crate"):
        return {"test-count": len(names), "rust-suites": {binary: {"testcases": dict.fromkeys(names, {})}}}

    def test_exact_inventory_accepts_both_lanes_without_warning(self):
        reconciled, warnings = validate_inventory(self.inventory, self.partition)
        self.assertEqual(warnings, [])
        self.assertEqual(reconciled, self.partition)
        for partition in (self.partition, reconciled):
            self.assertEqual(
                filter_expression(partition, "gpu"),
                "(package(=crate) & binary(=crate) & (test(=device_case)))",
            )
            self.assertEqual(
                filter_expression(partition, "host"),
                "not ((package(=crate) & binary(=crate) & (test(=device_case))))",
            )
        self.assertEqual(report(reconciled, "gpu"), report(self.partition, "gpu"))

    def test_unclassified_test_runs_in_gpu_lane_with_warning(self):
        # #3166: a test the table does not classify must not fail the run; it
        # runs on the device lane (never on the host complement) and is named.
        inventory = self.inventory_of(["host_case", "device_case", "mod::new_case"])
        reconciled, warnings = validate_inventory(inventory, self.partition)
        self.assertEqual(reconciled[("crate", "mod::new_case")], "gpu")
        self.assertEqual(reconciled[("crate", "host_case")], "host")
        self.assertEqual(warnings, ["WARNING: unclassified GPU test crate::mod::new_case -> gpu lane" + UNKNOWN])
        self.assertIn("test(=mod::new_case)", filter_expression(reconciled, "gpu"))
        # The host lane is the complement of every non-host test, so the
        # unclassified test is excluded from it.
        self.assertIn("test(=mod::new_case)", filter_expression(reconciled, "host"))
        self.assertTrue(filter_expression(reconciled, "host").startswith("not ("))

    def test_stale_entry_is_dropped_with_warning(self):
        inventory = self.inventory_of(["host_case"])
        reconciled, warnings = validate_inventory(inventory, self.partition)
        self.assertEqual(reconciled, {("crate", "host_case"): "host"})
        self.assertEqual(
            warnings,
            ["WARNING: stale partition entry crate::device_case (not in inventory) -> dropped" + UNKNOWN],
        )
        self.assertEqual(filter_expression(reconciled, "gpu"), "none()")

    def test_renamed_test_warns_both_ways(self):
        inventory = self.inventory_of(["host_case", "renamed"])
        reconciled, warnings = validate_inventory(inventory, self.partition)
        self.assertEqual(reconciled, {("crate", "host_case"): "host", ("crate", "renamed"): "gpu"})
        self.assertEqual(warnings, [
            "WARNING: unclassified GPU test crate::renamed -> gpu lane" + UNKNOWN,
            "WARNING: stale partition entry crate::device_case (not in inventory) -> dropped" + UNKNOWN,
        ])

    def test_empty_and_inconsistent_counts_fail(self):
        with self.assertRaisesRegex(ValueError, "empty or inconsistent"):
            validate_inventory({"test-count": 0, "rust-suites": {}}, {})
        self.inventory["test-count"] = 3
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            validate_inventory(self.inventory, self.partition)

    def test_failure_names_the_archive_it_validated(self):
        # #2390: a red job must name the archive it validated, so a reused
        # archive from another tree and a stale table here read differently.
        source = "archive key k, checkout revision r"
        self.inventory["test-count"] = 3
        with self.assertRaises(ValueError) as raised:
            validate_inventory(self.inventory, self.partition, source)
        self.assertIn(source, str(raised.exception))

    def test_warnings_name_the_archive_they_came_from(self):
        source = "archive key k, checkout revision r"
        inventory = self.inventory_of(["host_case", "renamed"])
        _, warnings = validate_inventory(inventory, self.partition, source)
        self.assertEqual(len(warnings), 2)
        for warning in warnings:
            self.assertTrue(warning.endswith(f" ({source})"), warning)

    def test_duplicate_assignments_and_unknown_lane_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inventory.tsv"
            for text in ("host\tx\tt\ngpu\tx\tt\n", "guess\tx\tt\n"):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    read_partition(path)

    def test_binary_identity_is_part_of_membership(self):
        partition = {("crate::integration", "device_case"): "gpu"}
        reconciled, warnings = validate_inventory(self.inventory, partition)
        # Same test name under another binary is a different test.
        self.assertNotIn(("crate::integration", "device_case"), reconciled)
        self.assertEqual(reconciled, {("crate", "host_case"): "gpu", ("crate", "device_case"): "gpu"})
        self.assertEqual(len(warnings), 3)
        self.assertIn("binary(=integration)", filter_expression(partition, "gpu"))

    def test_reviewed_exclusions_are_reported_not_passed(self):
        cuda = read_partition(ROOT / "scripts/ci/cuda_test_partition.tsv")
        pjrt = read_partition(ROOT / "scripts/ci/pjrt_test_partition.tsv")
        # The deletion of the CubeCL engine removed the only two-GPU and benchmark rows.
        self.assertEqual(sum(v == "two-gpu" for v in cuda.values()), 0)
        self.assertEqual(sum(v == "compile-only" for v in cuda.values()), 2)
        self.assertEqual(sum(v == "benchmark" for v in cuda.values()), 0)
        self.assertEqual(sum(v == "external-tool" for v in pjrt.values()), 2)
        self.assertNotIn("NOT RUN (two-gpu):", report(cuda, "gpu"))
        self.assertIn("NOT RUN (external-tool):", report(pjrt, "host"))
        self.assertNotIn("PASS", report(cuda, "gpu"))

    def test_host_execution_runs_beside_paid_lifecycle_and_gates_it_even_on_cache_hit(self):
        parent = (ROOT / ".github/workflows/runpod-gpu-test.yml").read_text()
        child = (ROOT / ".github/workflows/runpod-gpu-execute.yml").read_text()
        host_job = parent.split("\n  device-independent-tests:\n", 1)[1].split("\n  gpu-runtime:\n", 1)[0]
        archive_job = parent.split("\n  cuda-archive:\n", 1)[1].split("\n  device-independent-tests:\n", 1)[0]
        # The hosted lane moved out of the archive job, so the paid lifecycle
        # starts once the archives are uploaded instead of after these tests.
        self.assertNotIn("--lane host", archive_job)
        self.assertIn("needs: [authorize, cuda-archive]", host_job)
        self.assertIn("name: ${{ needs.cuda-archive.outputs.archive_artifact_name }}", host_job)
        host_step = host_job.split("      - name: Run device-independent CUDA and PJRT tests", 1)[1].split("      - ", 1)[0]
        self.assertNotIn("if:", host_step)
        installer = host_job.split("      - uses: taiki-e/install-action@", 1)[1].split("      - name:", 1)[0]
        self.assertIn("tool: nextest", installer)
        self.assertNotIn("if:", installer)
        self.assertLess(host_job.index("      - uses: taiki-e/install-action@"), host_job.index("      - name: Run device-independent CUDA and PJRT tests"))
        for kind in ("cuda", "pjrt"):
            self.assertIn(f"gpu_test_partition.py --kind {kind} --lane host", host_step)
            self.assertIn(f"gpu_test_partition.py --kind {kind} --lane gpu", child)
        # Parallel, not sequential: the paid lifecycle does not wait for it,
        # and the published gate requires it.
        self.assertIn("needs: [authorize, runpod-contract, pre-runpod-gate, cuda-archive, gpu-runtime]", parent)
        gate = parent.split("\n  ci-gpu-gate:\n", 1)[1].split("\n  fork-pr-verdict:\n", 1)[0]
        self.assertIn("      - device-independent-tests\n", gate)
        self.assertIn('record_result "device-independent-tests" "${DEVICE_INDEPENDENT_RESULT}"', gate)
        self.assertNotIn("cargo nextest run", child)

    def test_hardware_classification_is_not_a_name_heuristic(self):
        cuda = read_partition(ROOT / "scripts/ci/cuda_test_partition.tsv")
        self.assertEqual(cuda[("tenferro-gpu::storage_provider_cuda", "cuda_provider_does_not_expose_safe_unscoped_raw_access")], "host")
        self.assertEqual(cuda[("tenferro-linalg::integration", "determinant_extremes::cuda_complex_determinant_retains_existing_support")], "gpu")
        self.assertEqual(cuda[("tenferro-linalg::integration", "determinant_extremes::determinant_extremes_preserve_value_and_sign")], "host")

    def test_gpu_timeout_is_twice_the_observed_maximum(self):
        config = tomllib.loads((ROOT / "scripts/ci/gpu_nextest.toml").read_text())
        self.assertEqual(config["profile"]["gpu-ci"]["slow-timeout"], {
            "period": "100s", "terminate-after": 2, "grace-period": "10s",
        })

    def test_only_gpu_execution_selects_the_timeout_profile(self):
        for kind in ("cuda", "pjrt"):
            for lane in ("host", "gpu"):
                with self.subTest(kind=kind, lane=lane), \
                     patch("sys.argv", ["gpu_test_partition.py", "--kind", kind,
                                        "--lane", lane, "--archive-file", "tests.tar.zst"]), \
                     patch.dict(os.environ, {}, clear=True), \
                     patch("scripts.ci.gpu_test_partition.read_partition", return_value=self.partition), \
                     patch("scripts.ci.gpu_test_partition.subprocess.run") as run, \
                     patch("scripts.ci.gpu_test_partition.subprocess.Popen",
                           return_value=FakeProcess()) as popen:
                    run.return_value = subprocess.CompletedProcess([], 0, json.dumps(self.inventory))
                    self.assertEqual(main(), 0)
                    command = popen.call_args.args[0]
                    self.assertEqual(command[:3], ["cargo", "nextest", "run"])
                    if lane == "gpu":
                        self.assertEqual(command[command.index("--profile") + 1], "gpu-ci")
                        config_path = Path(command[command.index("--config-file") + 1])
                        self.assertEqual(config_path.resolve(), ROOT / "scripts/ci/gpu_nextest.toml")
                        self.assertEqual(popen.call_args.kwargs["env"]["TENFERRO_REQUIRE_GPU"], "1")
                    else:
                        self.assertNotIn("--profile", command)
                        self.assertNotIn("--config-file", command)

    def test_record_dir_saves_the_inventory_and_points_the_hook_at_an_empty_record(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch("sys.argv", ["gpu_test_partition.py", "--kind", "cuda", "--lane", "gpu",
                                "--archive-file", "tests.tar.zst", "--record-dir", tmp]), \
             patch.dict(os.environ, {}, clear=True), \
             patch("scripts.ci.gpu_test_partition.read_partition", return_value=self.partition), \
             patch("scripts.ci.gpu_test_partition.subprocess.run") as run, \
             patch("scripts.ci.gpu_test_partition.subprocess.Popen",
                   return_value=FakeProcess()) as popen:
            run.return_value = subprocess.CompletedProcess([], 0, json.dumps(self.inventory))
            self.assertEqual(main(), 0)
            inventory_path, opens_path = record_paths(Path(tmp), "cuda", "gpu")
            self.assertEqual(json.loads(inventory_path.read_text()), self.inventory)
            self.assertEqual(opens_path.read_text(), "")
            env = popen.call_args.kwargs["env"]
            self.assertEqual(env["TENFERRO_DEVICE_OPEN_RECORD"], str(opens_path.resolve()))
            # The mocked `git rev-parse` answers with the inventory, not a tree id.
            self.assertEqual((Path(tmp) / "source-tree.txt").read_text(), "unknown\n")

    def test_source_tree_is_the_checkout_tree_or_unknown(self):
        tree = source_tree(ROOT)
        self.assertRegex(tree, r"^([0-9a-f]{40}|[0-9a-f]{64})$")
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(source_tree(Path(tmp)), "unknown")

    def test_both_lanes_record_device_opens_and_upload_the_record(self):
        parent = (ROOT / ".github/workflows/runpod-gpu-test.yml").read_text()
        child = (ROOT / ".github/workflows/runpod-gpu-execute.yml").read_text()
        record = "TENFERRO_DEVICE_RECORD_DIR: ${{ runner.temp }}/device-record"
        host_step = parent.split("      - name: Run device-independent CUDA and PJRT tests", 1)[1].split("      - ", 1)[0]
        self.assertIn(record, host_step)
        for name in ("Run CUDA tests from archive", "Run OpenXLA PJRT E2E tests from archive"):
            step = child.split(f"      - name: {name}", 1)[1].split("      - ", 1)[0]
            self.assertIn(record, step)
        for text, lane in ((parent, "host"), (child, "gpu")):
            self.assertIn(f"name: gpu-device-record-{lane}-${{{{ github.run_id }}}}", text)


    def run_main(self, inventory, partition, environ=None, pins=Path(os.devnull),
                 process=None):
        stdout = io.StringIO()
        with patch("sys.argv", ["gpu_test_partition.py", "--kind", "cuda",
                                "--lane", "gpu", "--archive-file", "tests.tar.zst"]), \
             patch.dict(os.environ, environ or {}, clear=True), \
             patch("scripts.ci.gpu_test_partition.read_partition", return_value=partition), \
             patch("scripts.ci.gpu_test_partition.subprocess.run") as run, \
             patch("scripts.ci.gpu_test_partition.subprocess.Popen",
                   return_value=process or FakeProcess()) as popen, \
             patch("scripts.ci.gpu_test_partition.EXCEPTIONS", pins), \
             contextlib.redirect_stdout(stdout):
            run.return_value = subprocess.CompletedProcess([], 0, json.dumps(inventory))
            code = main()
        command = popen.call_args.args[0]
        return code, stdout.getvalue(), command[command.index("-E") + 1]

    def test_new_exception_pins_override_a_stale_table_before_selection(self):
        inventory = self.inventory_of(["host_case", "device_case", "new_case", "external_case"])
        with tempfile.TemporaryDirectory() as tmp:
            pins = Path(tmp) / "exceptions.tsv"
            pins.write_text(
                "cuda\tcompile-only\tcrate\tdevice_case\n"
                "cuda\tbenchmark\tcrate\tnew_case\n"
                "cuda\texternal-tool\tcrate\texternal_case\n"
            )
            code, output, expression = self.run_main(inventory, self.partition, pins=pins)
        self.assertEqual(code, 0)
        self.assertEqual(expression, "none()")
        self.assertIn("NOT RUN (compile-only): crate device_case", output)
        self.assertIn("NOT RUN (benchmark): crate new_case", output)
        self.assertIn("NOT RUN (external-tool): crate external_case", output)

    def test_main_exits_zero_and_prints_warnings_on_drift(self):
        partition = {**self.partition, ("crate", "gone_case"): "gpu"}
        inventory = self.inventory_of(["host_case", "device_case", "new_case"])
        code, output, expression = self.run_main(inventory, partition)
        self.assertEqual(code, 0)
        self.assertIn("WARNING: unclassified GPU test crate::new_case -> gpu lane" + UNKNOWN + "\n", output)
        self.assertIn("WARNING: stale partition entry crate::gone_case (not in inventory) -> dropped" + UNKNOWN + "\n", output)
        self.assertEqual(output.count("WARNING:"), 2)
        self.assertEqual(
            expression,
            "(package(=crate) & binary(=crate) & (test(=device_case) | test(=new_case)))",
        )

    def test_main_writes_warnings_to_step_summary(self):
        partition = {**self.partition, ("crate", "gone_case"): "gpu"}
        inventory = self.inventory_of(["host_case", "device_case", "new_case"])
        with tempfile.TemporaryDirectory() as tmp:
            summary = Path(tmp) / "summary.md"
            code, _, _ = self.run_main(
                inventory, partition, {"GITHUB_STEP_SUMMARY": str(summary)}
            )
            text = summary.read_text()
        self.assertEqual(code, 0)
        self.assertIn("WARNING: unclassified GPU test crate::new_case -> gpu lane" + UNKNOWN + "\n", text)
        self.assertIn(
            "WARNING: stale partition entry crate::gone_case (not in inventory) -> dropped" + UNKNOWN + "\n",
            text,
        )
        self.assertEqual(text.count("WARNING:"), 2)

    def test_main_consistent_table_prints_no_warning(self):
        code, output, expression = self.run_main(self.inventory, self.partition)
        self.assertEqual(code, 0)
        self.assertNotIn("WARNING", output)
        self.assertEqual(expression, filter_expression(self.partition, "gpu"))

    def test_failure_names_are_read_from_coloured_nextest_output(self):
        output = (
            "    Starting 2 tests\n"
            "\x1b[31;1m        FAIL\x1b[0m [   0.123s] crate::binary failing_case\n"
            "        PASS [   0.010s] crate::binary passing_case\n"
            "        FAIL [   0.456s] crate::binary second_failure\n"
        )
        self.assertEqual(
            failure_names(output),
            ["crate::binary failing_case", "crate::binary second_failure"],
        )

    def test_failing_run_prints_and_summarizes_failing_tests_and_tail(self):
        lines = [f"noise line {index}" for index in range(FAILURE_TAIL_LINES + 20)]
        lines[5] = "        FAIL [   0.123s] crate::binary failing_case"
        lines[6] = "        FAIL [   0.456s] crate::binary second_failure"
        lines.append("     Summary [   0.789s] 2 tests run: 2 failed, 0 passed")
        process = FakeProcess("\n".join(lines) + "\n", code=101)
        with tempfile.TemporaryDirectory() as tmp:
            summary = Path(tmp) / "summary.md"
            code, output, expression = self.run_main(
                self.inventory, self.partition,
                {"GITHUB_STEP_SUMMARY": str(summary)}, process=process,
            )
            summary_text = summary.read_text()
        self.assertEqual(code, 101)
        self.assertEqual(expression, filter_expression(self.partition, "gpu"))
        report = output[output.index("GPU test failure:"):]
        for text in (report, summary_text):
            self.assertIn("Failing tests (2):", text)
            self.assertIn("- crate::binary failing_case", text)
            self.assertIn("- crate::binary second_failure", text)
            self.assertIn(f"Last {FAILURE_TAIL_LINES} lines of the failing test output:", text)
            self.assertIn("Summary [   0.789s] 2 tests run: 2 failed, 0 passed", text)
            self.assertNotIn("noise line 0\n", text)
            self.assertNotIn("noise line 19\n", text)
            self.assertNotIn("noise line 20\n", text)
            self.assertIn("noise line 21\n", text)


if __name__ == "__main__":
    unittest.main()
