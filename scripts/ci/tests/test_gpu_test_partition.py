from pathlib import Path
import json
import os
import subprocess
import tempfile
import tomllib
import unittest
from unittest.mock import patch

from scripts.ci.gpu_test_partition import (
    filter_expression,
    main,
    read_partition,
    record_paths,
    report,
    validate_inventory,
)

ROOT = Path(__file__).resolve().parents[3]


class GpuTestPartitionTests(unittest.TestCase):
    def setUp(self):
        self.partition = {("crate", "host_case"): "host", ("crate", "device_case"): "gpu"}
        self.inventory = {
            "test-count": 2,
            "rust-suites": {"crate": {"testcases": {"host_case": {}, "device_case": {}}}},
        }

    def test_exact_inventory_accepts_both_lanes(self):
        self.assertEqual(validate_inventory(self.inventory, self.partition), (self.partition, []))
        self.assertEqual(
            filter_expression(self.partition, "gpu"),
            "(package(=crate) & binary(=crate) & (test(=device_case)))",
        )
        self.assertEqual(
            filter_expression(self.partition, "host"),
            "not ((package(=crate) & binary(=crate) & (test(=device_case))))",
        )

    def test_new_tests_run_on_the_device_and_absent_rows_are_dropped_with_warnings(self):
        # #3166: a stale table must not stop every PR's gate; the device-open record of the
        # gpu lane classifies the new test at the next generation.
        inventory = {"test-count": 2, "rust-suites": {"crate": {"testcases": {"host_case": {}, "renamed": {}}}}}
        partition, warnings = validate_inventory(inventory, self.partition, "archive key k, checkout revision r")
        self.assertEqual(partition, {("crate", "host_case"): "host", ("crate", "renamed"): "gpu"})
        self.assertEqual(len(warnings), 2)
        self.assertIn("unclassified test runs in the gpu lane: crate renamed", warnings[0])
        self.assertIn("absent from the archive, dropped: crate device_case", warnings[1])
        # A red or warned job names the archive it validated (#2390).
        self.assertTrue(all("archive key k, checkout revision r" in w for w in warnings))
        self.assertIn("test(=renamed)", filter_expression(partition, "gpu"))
        self.assertTrue(filter_expression(partition, "host").startswith("not ("))

    def test_empty_and_inconsistent_counts_fail(self):
        with self.assertRaisesRegex(ValueError, "empty or inconsistent"):
            validate_inventory({"test-count": 0, "rust-suites": {}}, {})
        self.inventory["test-count"] = 3
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            validate_inventory(self.inventory, self.partition)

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
        self.assertNotIn(("crate::integration", "device_case"), reconciled)
        self.assertEqual(len(warnings), 3)
        self.assertIn("binary(=integration)", filter_expression(partition, "gpu"))

    def test_reviewed_exclusions_are_reported_not_passed(self):
        cuda = read_partition(ROOT / "scripts/ci/cuda_test_partition.tsv")
        pjrt = read_partition(ROOT / "scripts/ci/pjrt_test_partition.tsv")
        # The deletion of the CubeCL engine removed the only two-GPU and benchmark rows.
        self.assertEqual(sum(v == "two-gpu" for v in cuda.values()), 0)
        self.assertEqual(sum(v == "compile-only" for v in cuda.values()), 2)
        self.assertEqual(sum(v == "benchmark" for v in cuda.values()), 0)
        self.assertEqual(sum(v == "external-tool" for v in pjrt.values()), 3)
        self.assertNotIn("NOT RUN (two-gpu):", report(cuda, "gpu"))
        self.assertIn("NOT RUN (external-tool):", report(pjrt, "host"))
        self.assertNotIn("PASS", report(cuda, "gpu"))

    def test_host_execution_is_required_before_paid_lifecycle_even_on_cache_hit(self):
        parent = (ROOT / ".github/workflows/runpod-gpu-test.yml").read_text()
        child = (ROOT / ".github/workflows/runpod-gpu-execute.yml").read_text()
        host_step = parent.split("      - name: Run device-independent CUDA and PJRT tests", 1)[1].split("      - uses:", 1)[0]
        self.assertNotIn("if:", host_step)
        installer = parent.split("      - uses: taiki-e/install-action@", 1)[1].split("      - name:", 1)[0]
        self.assertIn("tool: nextest", installer)
        self.assertNotIn("if:", installer)
        self.assertLess(parent.index("      - uses: taiki-e/install-action@"), parent.index("      - name: Run device-independent CUDA and PJRT tests"))
        for kind in ("cuda", "pjrt"):
            self.assertIn(f"gpu_test_partition.py --kind {kind} --lane host", host_step)
            self.assertIn(f"gpu_test_partition.py --kind {kind} --lane gpu", child)
        self.assertIn("needs: [authorize, runpod-contract, pre-runpod-gate, cuda-archive, gpu-runtime]", parent)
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
                     patch("scripts.ci.gpu_test_partition.subprocess.run") as run:
                    run.return_value = subprocess.CompletedProcess([], 0, json.dumps(self.inventory))
                    self.assertEqual(main(), 0)
                    command = run.call_args.args[0]
                    self.assertEqual(command[:3], ["cargo", "nextest", "run"])
                    if lane == "gpu":
                        self.assertEqual(command[command.index("--profile") + 1], "gpu-ci")
                        config_path = Path(command[command.index("--config-file") + 1])
                        self.assertEqual(config_path.resolve(), ROOT / "scripts/ci/gpu_nextest.toml")
                        self.assertEqual(run.call_args.kwargs["env"]["TENFERRO_REQUIRE_GPU"], "1")
                    else:
                        self.assertNotIn("--profile", command)
                        self.assertNotIn("--config-file", command)

    def test_record_dir_saves_the_inventory_and_points_the_hook_at_an_empty_record(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch("sys.argv", ["gpu_test_partition.py", "--kind", "cuda", "--lane", "gpu",
                                "--archive-file", "tests.tar.zst", "--record-dir", tmp]), \
             patch.dict(os.environ, {}, clear=True), \
             patch("scripts.ci.gpu_test_partition.read_partition", return_value=self.partition), \
             patch("scripts.ci.gpu_test_partition.subprocess.run") as run:
            run.return_value = subprocess.CompletedProcess([], 0, json.dumps(self.inventory))
            self.assertEqual(main(), 0)
            inventory_path, opens_path = record_paths(Path(tmp), "cuda", "gpu")
            self.assertEqual(json.loads(inventory_path.read_text()), self.inventory)
            self.assertEqual(opens_path.read_text(), "")
            env = run.call_args.kwargs["env"]
            self.assertEqual(env["TENFERRO_DEVICE_OPEN_RECORD"], str(opens_path.resolve()))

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


if __name__ == "__main__":
    unittest.main()
