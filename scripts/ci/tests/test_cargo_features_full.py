"""tenferro-rs#2909: every dtype / op-family feature of a tenferro crate is in its `full` union."""

import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FAMILY_FEATURES = {"fused", "nn", "simd-math"}
# Host-check hooks: deliberately outside `full` (F1).
NOT_IN_FULL = {"ledger", "route-report"}


def kernel_feature(name: str) -> bool:
    return name.startswith("dtype-") or name in FAMILY_FEATURES


class FullFeatureTests(unittest.TestCase):
    def test_full_is_the_union_of_every_dtype_and_family_feature(self):
        checked = 0
        for manifest in sorted((ROOT / "crates").glob("*/Cargo.toml")):
            features = tomllib.loads(manifest.read_text()).get("features", {})
            kernels = {name for name in features if kernel_feature(name)}
            if not kernels:
                continue
            checked += 1
            where = manifest.parent.name
            self.assertIn("full", features, f"{where} has kernel features but no `full`")
            self.assertEqual(features.get("default"), ["full"], f"{where}: default must be [full]")
            full = set(features["full"])
            self.assertEqual(
                kernels - full, set(), f"{where}: kernel features missing from `full`"
            )
            self.assertEqual(
                full & NOT_IN_FULL, set(), f"{where}: host-check hooks must not be in `full`"
            )
        self.assertGreaterEqual(checked, 6, "expected cpu, cpu-basic, cpu-fused, kernels, linalg, einsum, fft")

    def test_complex_features_imply_their_real_part(self):
        for manifest in sorted((ROOT / "crates").glob("*/Cargo.toml")):
            features = tomllib.loads(manifest.read_text()).get("features", {})
            if "dtype-c64" not in features or "dtype-f64" not in features:
                continue
            # Direct `dtype-f64` in the list, or a forwarder: the crate named in the forwarded
            # feature carries the implication (checked in its own manifest).
            for complex_, real in (("dtype-c64", "dtype-f64"), ("dtype-c32", "dtype-f32")):
                members = features[complex_]
                forwarded = [m for m in members if m.endswith("/" + complex_)]
                self.assertTrue(
                    real in members or forwarded,
                    f"{manifest.parent.name}: {complex_} must imply {real} or forward it",
                )


if __name__ == "__main__":
    unittest.main()
