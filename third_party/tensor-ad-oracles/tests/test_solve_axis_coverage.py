"""Focused regression tests for solve/solve_triangular size and conditioning cases."""

from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

from generators import pytorch_v1, solve_axis_coverage
from validators import replay
from validators.encoding import decode_tensor_map

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = REPO_ROOT / "schema" / "case.schema.json"


class SolveAxisCoverageTests(unittest.TestCase):
    def test_matrix_semantics_and_condition_bands(self) -> None:
        import torch

        expected_shapes = {
            "n33_b2": ((2, 33, 33), (2, 33, 3)),
            "n100": ((100, 100), (100, 3)),
            "n10_k1e3": ((10, 10), (10, 3)),
            "n10_k1e6": ((10, 10), (10, 3)),
        }

        for op in solve_axis_coverage.SUPPORTED_OPS:
            for profile in solve_axis_coverage.PROFILES:
                sample = solve_axis_coverage.build_sample(
                    torch,
                    op=op,
                    profile_name=profile.profile,
                )
                a = sample.inputs["a"]
                b = sample.inputs["b"]
                a_shape, b_shape = expected_shapes[profile.profile]
                self.assertEqual(tuple(a.shape), a_shape)
                self.assertEqual(tuple(b.shape), b_shape)
                self.assertEqual(a.dtype, torch.float64)
                self.assertEqual(b.dtype, torch.float64)
                self.assertEqual(sample.case_id, f"{op}_f64_identity_axis_{profile.profile}")
                self.assertEqual(sample.seed, 310011)

                if op == "solve":
                    self.assertEqual(sample.op_kwargs, {})
                    # Row rolling shifts the dominant diagonal out of (0, 0) to exercise pivoting.
                    a0 = a[0] if a.ndim == 3 else a
                    self.assertGreater(abs(float(a0[1, 0].item())), abs(float(a0[0, 0].item())))
                else:
                    self.assertEqual(
                        sample.op_kwargs,
                        {"left": True, "upper": True, "unitriangular": False},
                    )
                    # Stored matrix is upper triangular.
                    self.assertTrue(torch.equal(a, torch.triu(a)))

                min_k, max_k = solve_axis_coverage.measure_cond_2_bounds(
                    torch,
                    op=op,
                    a=a,
                    op_kwargs=sample.op_kwargs,
                )
                self.assertEqual(sample.coverage["profile"], profile.profile)
                self.assertAlmostEqual(sample.coverage["min_cond_2"], min_k, places=9)
                self.assertAlmostEqual(sample.coverage["max_cond_2"], max_k, places=9)
                self.assertGreaterEqual(min_k, profile.min_cond_2_gate)
                self.assertLessEqual(max_k, profile.max_cond_2_gate)

                # Probe directions and cotangents are unit-norm per tensor.
                for tensor in (*sample.direction.values(), *sample.cotangent.values()):
                    self.assertTrue(
                        math.isclose(
                            float(torch.linalg.vector_norm(tensor).item()),
                            1.0,
                            rel_tol=1e-12,
                            abs_tol=1e-12,
                        )
                    )

                if profile.grade_end is not None:
                    # Row grading attenuates the last row relative to row 0 in a, b, da, db.
                    for tensor in (a, b, sample.direction["a"], sample.direction["b"]):
                        row0 = float(torch.linalg.vector_norm(tensor[0]).item())
                        row_last = float(torch.linalg.vector_norm(tensor[-1]).item())
                        self.assertGreater(row0 / row_last, 100.0)

    def test_effective_matrix_respects_triangular_flags(self) -> None:
        import torch

        raw = torch.tensor(
            [
                [10.0, 2.0, 3.0],
                [1e6, 5.0, 4.0],
                [1e6, 1e6, 1.0],
            ],
            dtype=torch.float64,
        )
        # Upper non-unit ignores strict lower triangle (the 1e6 entries).
        eff_upper = solve_axis_coverage.effective_matrix(
            torch,
            op="solve_triangular",
            a=raw,
            op_kwargs={"upper": True, "unitriangular": False},
        )
        self.assertTrue(torch.equal(eff_upper, torch.triu(raw)))
        min_k, max_k = solve_axis_coverage.measure_cond_2_bounds(
            torch,
            op="solve_triangular",
            a=raw,
            op_kwargs={"upper": True, "unitriangular": False},
        )
        self.assertLess(max_k, 100.0)
        self.assertEqual(min_k, max_k)

        # Unitriangular overrides the diagonal to ones.
        eff_unit = solve_axis_coverage.effective_matrix(
            torch,
            op="solve_triangular",
            a=raw,
            op_kwargs={"upper": True, "unitriangular": True},
        )
        self.assertTrue(
            torch.equal(torch.diagonal(eff_unit), torch.ones(3, dtype=torch.float64))
        )

    def test_generated_records_validate_schema_and_live_replay(self) -> None:
        import jsonschema
        import torch

        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        for op in solve_axis_coverage.SUPPORTED_OPS:
            records = pytorch_v1.generate_solve_axis_coverage_records(op)
            self.assertEqual(len(records), 4)
            with tempfile.TemporaryDirectory() as tmpdir:
                path = Path(tmpdir) / f"{op}.jsonl"
                path.write_text(
                    "\n".join(json.dumps(rec, sort_keys=True) for rec in records) + "\n",
                    encoding="utf-8",
                )
                for record in records:
                    jsonschema.validate(instance=record, schema=schema)
                    self.assertEqual(
                        record["comparison"],
                        solve_axis_coverage.default_comparison(),
                    )
                    self.assertIn("hvp", record["probes"][0]["pytorch_ref"])
                    self.assertIn("hvp", record["probes"][0]["fd_ref"])
                result = replay.replay_case_file(path)
                self.assertEqual(result.failures, [])
                self.assertEqual(result.checked, 4)

            # Mutating recorded cond2 outside the band or away from recomputation must fail.
            bad_band = copy.deepcopy(records[2])
            bad_band["coverage"]["max_cond_2"] = 1e9
            inputs = decode_tensor_map(bad_band["inputs"])
            with self.assertRaisesRegex(ValueError, "outside declared band"):
                solve_axis_coverage.validate_coverage_metadata(torch, bad_band, inputs)

            bad_mismatch = copy.deepcopy(records[2])
            bad_mismatch["coverage"]["min_cond_2"] = 600.0
            bad_mismatch["coverage"]["max_cond_2"] = 600.0
            with self.assertRaisesRegex(ValueError, "disagrees with recomputed"):
                solve_axis_coverage.validate_coverage_metadata(torch, bad_mismatch, inputs)

            # Truncating batch or core shape must fail.
            truncated_batch = copy.deepcopy(records[0])
            inputs_b2 = decode_tensor_map(truncated_batch["inputs"])
            inputs_b1 = {"a": inputs_b2["a"][:1], "b": inputs_b2["b"][:1]}
            with self.assertRaisesRegex(ValueError, "expects batch shape"):
                solve_axis_coverage.validate_coverage_metadata(torch, truncated_batch, inputs_b1)

            truncated_core = copy.deepcopy(records[1])
            inputs_n100 = decode_tensor_map(truncated_core["inputs"])
            inputs_n10 = {"a": inputs_n100["a"][:10, :10], "b": inputs_n100["b"][:10, :]}
            with self.assertRaisesRegex(ValueError, "expects matrix core"):
                solve_axis_coverage.validate_coverage_metadata(torch, truncated_core, inputs_n10)


if __name__ == "__main__":
    unittest.main()
