#!/usr/bin/env python3
"""Tests for scripts/gen-correctness-matrix.py."""
from __future__ import annotations

import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "gen-correctness-matrix.py"


def load_generator():
    spec = importlib.util.spec_from_file_location("gen_correctness_matrix", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def record(case_id, op, dtype, shape, family="identity", behavior="success"):
    return {
        "case_id": case_id,
        "op": op,
        "dtype": dtype,
        "family": family,
        "expected_behavior": behavior,
        "inputs": {"a": {"shape": shape, "order": "row_major", "dtype": dtype, "data": []}},
        "provenance": {"seed": 17, "torch_version": "2.10.0"},
    }


def test_case_class_from_shapes() -> None:
    gen = load_generator()
    assert gen.case_class(record("a", "x", "float64", [3, 3])) == "normal"
    assert gen.case_class(record("a", "x", "float64", [0, 3])) == "zero-sized"
    assert gen.case_class(record("a", "x", "float64", [2, 2, 3, 3])) == "high rank"
    strided = record("a", "x", "float64", [3, 3])
    strided["inputs"]["a"]["order"] = "col_major"
    assert gen.case_class(strided) == "strided"


def test_render_reports_pass_fail_and_unsupported() -> None:
    gen = load_generator()
    records = [
        record("svd_f64_001", "svd", "float64", [3, 3]),
        record("svd_f64_002", "svd", "float64", [0, 3]),
        record("zzz_f64_001", "zzz_unlisted_op", "float64", [3]),
    ]
    results = {
        "svd_f64_001": {
            "case_id": "svd_f64_001", "op": "svd", "dtype": "float64", "status": "pass", "error": None,
            "max_abs_diff": {"jvp": 1e-12, "vjp": 2e-12, "hvp": None},
            "tolerance": {"first_order": {"atol": 1e-6, "rtol": 1e-3}, "second_order": None},
        },
        "svd_f64_002": {
            "case_id": "svd_f64_002", "op": "svd", "dtype": "float64", "status": "fail",
            "error": "mismatch at flat index 0", "max_abs_diff": {"jvp": 0.5, "vjp": None, "hvp": None},
            "tolerance": {"first_order": {"atol": 1e-6, "rtol": 1e-3}, "second_order": None},
        },
    }
    env = {k: "x" for k in ["commit", "dirty", "cpu", "threads", "os", "rustc", "cargo", "gpu", "cuda"]}
    page = gen.render(records, results, env)
    assert "1/1 pass" in page  # normal cell
    assert "**FAIL** 0/1 pass" in page  # zero-sized cell
    assert "`svd_f64_002`" in page and "mismatch at flat index 0" in page  # failed case listed
    assert "2.00e-12" in page and "5.00e-01" in page  # max errors
    assert "not run (1)" in page  # a record with neither result nor adapter entry is not hidden


def test_checked_in_page_matches_database_inventory() -> None:
    gen = load_generator()
    assert gen.check() == 0


if __name__ == "__main__":
    test_case_class_from_shapes()
    test_render_reports_pass_fail_and_unsupported()
    test_checked_in_page_matches_database_inventory()
