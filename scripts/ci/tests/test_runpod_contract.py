import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.ci.runpod_contract import (
    CatalogValidationResult,
    ContractError,
    configured_min_cuda_version,
    configured_gpu_tiers,
    extract_gpu_type_ids,
    resolve_local_ref,
    schema_properties,
    validate_gpu_tiers,
    validate_min_cuda_version,
    validate_gpu_type_ids,
)


ROOT = Path(__file__).resolve().parents[3]
FIXTURES = Path(__file__).with_name("fixtures")
SCHEMA_PATH = FIXTURES / "runpod_v2_openapi.json"
SCHEMA = json.loads(SCHEMA_PATH.read_text())
CATALOG = {"gpus": [{"id": "NVIDIA A40"}, {"id": "NVIDIA GeForce RTX 4090"}]}


class RunPodContractTests(unittest.TestCase):
    def test_minimum_cuda_version_requires_explicit_major_minor(self) -> None:
        self.assertEqual(
            configured_min_cuda_version({"min_cuda_version": "12.6"}), "12.6"
        )
        for value in (None, [], ["12.8"], "12", "", "12.x"):
            with self.subTest(value=value), self.assertRaises(ContractError):
                configured_min_cuda_version({"min_cuda_version": value})
        with self.assertRaises(ContractError):
            configured_min_cuda_version({
                "min_cuda_version": "12.6", "allowed_cuda_versions": ["13.0"]
            })

    def test_configured_gpu_tiers_preserve_order(self) -> None:
        tiers = configured_gpu_tiers(
            {
                "gpu_tiers": [
                    {
                        "name": "cheap",
                        "gpu_type_ids": ["NVIDIA A40"],
                    },
                    {
                        "name": "premium",
                        "gpu_type_ids": ["NVIDIA L40S"],
                    },
                ]
            }
        )
        self.assertEqual(
            tiers,
            [
                ("cheap", ("NVIDIA A40",)),
                ("premium", ("NVIDIA L40S",)),
            ],
        )

    def test_configured_gpu_tiers_reject_duplicates(self) -> None:
        with self.assertRaisesRegex(ContractError, "duplicate GPU ID"):
            configured_gpu_tiers(
                {
                    "gpu_tiers": [
                        {
                            "name": "cheap",
                            "gpu_type_ids": ["NVIDIA A40"],
                        },
                        {
                            "name": "premium",
                            "gpu_type_ids": ["NVIDIA A40"],
                        },
                    ]
                }
            )

    def test_extract_gpu_ids_uses_catalog_not_schema_enum(self):
        self.assertEqual(
            extract_gpu_type_ids(CATALOG),
            frozenset({"NVIDIA A40", "NVIDIA GeForce RTX 4090"}),
        )
        validate_gpu_type_ids(SCHEMA, ["NVIDIA A40"], CATALOG)

    def test_invalid_catalog_ids_are_reported(self):
        with self.assertRaisesRegex(ContractError, "Tesla T4.*Unknown GPU"):
            validate_gpu_type_ids(SCHEMA, ["Tesla T4", "Unknown GPU"], CATALOG)

    def test_cuda_validation_checks_v2_pattern_not_old_enum(self):
        validate_min_cuda_version(SCHEMA, "12.6")
        with self.assertRaisesRegex(ContractError, "13"):
            validate_min_cuda_version(SCHEMA, "13")

    def test_cuda_floor_requires_string_field_in_live_create_schema(self):
        schema = copy.deepcopy(SCHEMA)
        gpu_properties = schema_properties(
            schema, {"$ref": "#/components/schemas/CreateGpuConfig"}
        )
        gpu_properties["minCudaVersion"]["type"] = "integer"
        with self.assertRaisesRegex(ContractError, "minCudaVersion"):
            validate_min_cuda_version(schema, "12.6")

    def test_missing_v2_post_schema_is_a_hard_error(self):
        with self.assertRaisesRegex(ContractError, "POST /v2/pods"):
            validate_gpu_type_ids({"paths": {}}, ["NVIDIA A40"], CATALOG)

    def test_non_local_reference_is_rejected(self):
        with self.assertRaisesRegex(ContractError, "non-local"):
            resolve_local_ref(SCHEMA, "https://example.test/CreatePod")

    def test_malformed_catalog_is_rejected(self):
        for catalog in ({}, {"gpus": []}, {"gpus": [{"id": 7}]}):
            with self.assertRaises(ContractError):
                extract_gpu_type_ids(catalog)

    def test_generated_payload_matches_published_v2_schema(self):
        from scripts.ci.runpod_client import build_pod_payload

        config = json.loads(
            (Path(__file__).resolve().parents[1] / "runpod_config.json").read_text()
        )
        payload = build_pod_payload(config, "image", "startup", "jit", ["NVIDIA A40"])
        properties = schema_properties(SCHEMA, {"$ref": "#/components/schemas/CreatePodRequest"})
        self.assertLessEqual(set(payload), set(properties))
        self.assertNotIn("gpuTypeIds", properties)
        self.assertEqual(payload["image"], "image")
        self.assertEqual(payload["entrypoint"], ["bash", "-lc"])
        self.assertEqual(payload["cmd"], ["startup"])
        for field in ("gpu", "mounts"):
            allowed = schema_properties(SCHEMA, properties[field])
            self.assertLessEqual(set(payload[field]), set(allowed))
        self.assertEqual(payload["gpu"]["id"], "NVIDIA A40")
        self.assertEqual(payload["gpu"]["count"], config["gpu_count"])
        self.assertEqual(payload["mounts"]["persistent"], {"size": config["volume_gb"], "path": config["volume_mount_path"]})

    def test_runpod_config_drops_a2000_only_from_cost_preferred(self) -> None:
        config = json.loads(
            (Path(__file__).resolve().parents[1] / "runpod_config.json").read_text()
        )
        tiers = dict(configured_gpu_tiers(config))
        self.assertNotIn("NVIDIA RTX A2000", tiers["cost-preferred"])
        self.assertEqual(tiers["cost-preferred"][0], "NVIDIA GeForce RTX 3070")
        self.assertEqual(
            set(tiers), {"cost-preferred", "premium", "a100"}
        )

    def test_validate_gpu_tiers_skips_absent_id_and_counts_matches(self) -> None:
        result = validate_gpu_tiers(
            SCHEMA,
            [
                ("cost-preferred", ("NVIDIA RTX A2000", "NVIDIA A40")),
                ("premium", ("NVIDIA GeForce RTX 4090",)),
            ],
            CATALOG,
        )
        self.assertEqual(
            result,
            CatalogValidationResult(
                matched_count=2,
                configured_count=3,
                missing_by_tier=(("cost-preferred", "NVIDIA RTX A2000"),),
            ),
        )

    def test_validate_gpu_tiers_fails_when_one_tier_has_all_ids_absent(self) -> None:
        with self.assertRaisesRegex(
            ContractError,
            r"premium \(absent: NVIDIA RTX A2000, NVIDIA L40S\)",
        ):
            validate_gpu_tiers(
                SCHEMA,
                [
                    ("cost-preferred", ("NVIDIA A40",)),
                    ("premium", ("NVIDIA RTX A2000", "NVIDIA L40S")),
                ],
                CATALOG,
            )

    def _run_contract_cli(
        self,
        tiers: list[dict[str, object]],
        catalog: dict[str, object],
    ) -> subprocess.CompletedProcess[str]:
        config = {
            "min_cuda_version": "12.6",
            "gpu_tiers": tiers,
        }
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            config_path = tmp / "runpod_config.json"
            catalog_path = tmp / "catalog.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
            return subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.ci.runpod_contract",
                    "--config",
                    str(config_path),
                    "--schema-file",
                    str(SCHEMA_PATH),
                    "--catalog-file",
                    str(catalog_path),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=10,
            )

    def test_cli_offline_missing_a2000_warns_with_id_and_tier_and_succeeds(self) -> None:
        result = self._run_contract_cli(
            [
                {
                    "name": "cost-preferred",
                    "gpu_type_ids": ["NVIDIA RTX A2000", "NVIDIA A40"],
                },
                {
                    "name": "premium",
                    "gpu_type_ids": ["NVIDIA GeForce RTX 4090"],
                },
            ],
            CATALOG,
        )
        self.assertEqual(result.returncode, 0)
        self.assertEqual(
            result.stdout,
            "RunPod v2 catalog recognizes 2 of 3 configured GPU IDs "
            "(skipped 1 absent); CUDA version syntax is valid: >= 12.6. "
            "Live capacity is checked separately.\n",
        )
        self.assertEqual(
            result.stderr,
            "RunPod contract warning: skipping absent v2 catalog GPU ID "
            "'NVIDIA RTX A2000' in tier 'cost-preferred'\n",
        )

    def test_cli_offline_all_ids_present_reports_exact_output(self) -> None:
        result = self._run_contract_cli(
            [
                {"name": "cost-preferred", "gpu_type_ids": ["NVIDIA A40"]},
                {"name": "premium", "gpu_type_ids": ["NVIDIA GeForce RTX 4090"]},
            ],
            CATALOG,
        )
        self.assertEqual(result.returncode, 0)
        self.assertEqual(
            result.stdout,
            "RunPod v2 catalog recognizes all 2 configured GPU IDs; "
            "CUDA version syntax is valid: >= 12.6. "
            "Live capacity is checked separately.\n",
        )
        self.assertEqual(result.stderr, "")

    def test_cli_offline_all_ids_of_one_tier_absent_fails_despite_valid_tier(
        self,
    ) -> None:
        result = self._run_contract_cli(
            [
                {"name": "cost-preferred", "gpu_type_ids": ["NVIDIA A40"]},
                {
                    "name": "premium",
                    "gpu_type_ids": ["NVIDIA RTX A2000", "NVIDIA L40S"],
                },
            ],
            CATALOG,
        )
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        self.assertEqual(
            result.stderr,
            "RunPod contract error: configured RunPod GPU tier(s) have no IDs "
            "in v2 catalog: premium (absent: NVIDIA RTX A2000, NVIDIA L40S)\n",
        )


if __name__ == "__main__":
    unittest.main()
