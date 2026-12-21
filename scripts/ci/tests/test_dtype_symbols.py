#!/usr/bin/env python3
"""Unit tests for the dtype-symbol classifiers in `scripts/ci/check_dtype_symbols.py`."""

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
        self.assertFalse(self.checker.is_owned(symbol))

    def test_external_trait_impl_with_nested_tcontract_trait_in_self_is_not_owned(self):
        for symbol in (
            "<alloc::vec::Vec<<Foo as tcontract_kernel::Trait<f32>>::Assoc> as core::ops::Drop>::drop",
            "<<Foo as tcontract_kernel::Trait<f32>>::Assoc as core::fmt::Debug>::fmt",
        ):
            with self.subTest(symbol=symbol):
                self.assertFalse(self.checker.is_owned(symbol))

    def test_outermost_strided_or_tcontract_paths_are_owned(self):
        for symbol in (
            "tcontract_kernel::select::registry<f32>",
            "strided_basic::block<f32>",
            "<Foo as tcontract_kernel::Trait<f32>>::method",
        ):
            with self.subTest(symbol=symbol):
                self.assertTrue(self.checker.is_owned(symbol))

    def test_generic_self_trait_impl_is_owned(self):
        for symbol in (
            "<num_complex::Complex<f32> as tcontract_kernel::Trait>::method",
            "<Foo<f32> as tcontract_kernel::Trait>::method",
            "<Foo<Bar<f32>, Baz<u8>> as strided_kernel::Kernel>::run",
            "<fn(f32) -> f32 as tcontract_kernel::Trait>::method",
        ):
            with self.subTest(symbol=symbol):
                self.assertTrue(self.checker.is_owned(symbol))


class F32PatternTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.checker = load_checker()

    def test_f32_as_intermediate_generic_argument_matches(self):
        for symbol in (
            "strided_basic::foo<A, f32, B>",
            "strided_basic::foo<A,f32,B>",
            "tcontract_kernel::bar<A, B, f32, C>",
        ):
            with self.subTest(symbol=symbol):
                self.assertIsNotNone(self.checker.F32.search(symbol))

    def test_f32_as_trait_impl_self_type_matches(self):
        for symbol in (
            "<f32 as tcontract_kernel::Trait>::method",
            "<<f32 as tcontract_kernel::Trait>::Assoc as Other>::method",
        ):
            with self.subTest(symbol=symbol):
                self.assertIsNotNone(self.checker.F32.search(symbol))

    def test_f32_other_generic_positions_and_complex_match(self):
        for symbol in (
            "strided_basic::foo<f32>",
            "strided_basic::foo<f32, B>",
            "strided_basic::foo<A, f32>",
            "num_complex::Complex<f32>",
            "tcontract_kernel::foo::Complex32",
        ):
            with self.subTest(symbol=symbol):
                self.assertIsNotNone(self.checker.F32.search(symbol))

    def test_non_f32_type_identifiers_do_not_match(self):
        for symbol in (
            "strided_basic::foo<f32_helper>",
            "strided_basic::foo<A, f32x4, B>",
            "strided_basic::foo<A, my_f32, B>",
            "strided_basic::f32::disabled_error",
            "<f32_t as tcontract_kernel::Trait>::method",
        ):
            with self.subTest(symbol=symbol):
                self.assertIsNone(self.checker.F32.search(symbol))


if __name__ == "__main__":
    unittest.main()
