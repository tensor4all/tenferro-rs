#!/usr/bin/env python3
"""Unit tests for the owned-symbol classifier in `scripts/ci/check_dtype_symbols.py`."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "check_dtype_symbols.py"


def load_checker():
    spec = importlib.util.spec_from_file_location("check_dtype_symbols", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_dtype_symbols"] = module
    spec.loader.exec_module(module)
    return module


class OwnedSymbolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checker = load_checker()

    def test_external_generic_mentioning_a_tcontract_trait_is_not_owned(self):
        symbol = "core::ptr::drop_in_place<<Foo as tcontract_kernel::Trait<f32>>::Assoc>"
        self.assertIsNone(self.checker.OWNED.search(symbol))

    def test_outermost_strided_or_tcontract_paths_are_owned(self):
        for symbol in (
            "tcontract_kernel::select::registry<f32>",
            "strided_basic::block<f32>",
            "<Foo as tcontract_kernel::Trait<f32>>::method",
        ):
            with self.subTest(symbol=symbol):
                self.assertIsNotNone(self.checker.OWNED.search(symbol))


if __name__ == "__main__":
    unittest.main()
