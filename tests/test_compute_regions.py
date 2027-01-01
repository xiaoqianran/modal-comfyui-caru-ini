"""Offline scheduling and boundary tests. No Modal deployment or containers."""
from pathlib import Path
import unittest

from runtime_policy import resolve_compute_regions

ROOT = Path(__file__).resolve().parents[1]


class GlobalRegionTests(unittest.TestCase):
    def test_global_default_and_explicit_overrides(self):
        for env in ({}, {"MODAL_COMPUTE_REGION": ""},
                    {"MODAL_COMPUTE_REGION": "auto"},
                    {"MODAL_COMPUTE_REGION": "global", "MODAL_REGION": "us"}):
            self.assertIsNone(resolve_compute_regions(env))
        self.assertEqual(resolve_compute_regions({"MODAL_REGION": "ap-south"}), ["ap-south"])
        self.assertEqual(resolve_compute_regions({"MODAL_COMPUTE_REGION": "jp, ca, jp",
                                                 "MODAL_REGION": "us"}), ["jp", "ca"])

    def test_actual_location_is_not_a_remote_configuration(self):
        self.assertIsNone(resolve_compute_regions({"MODAL_REGION":"us-east"}, local=False))
        self.assertEqual(resolve_compute_regions({"MODAL_COMPUTE_REGION":"jp",
                                                  "MODAL_REGION":"ap-northeast"},local=False), ["jp"])

    def test_mixed_global_directives_rejected(self):
        for val in ("auto,jp", "jp,,ca", "jp,global"):
            with self.assertRaises(ValueError):
                resolve_compute_regions({"MODAL_COMPUTE_REGION":val})

    def test_deployment_uses_policy_and_does_not_write_reserved_env(self):
        source=(ROOT/"comfyui.py").read_text(encoding="utf8")
        self.assertIn("MODAL_REGIONS = resolve_compute_regions(local=modal.is_local())",source)
        self.assertIn('region=MODAL_REGIONS',source)
        self.assertIn('"MODAL_COMPUTE_REGION": ",".join(MODAL_REGIONS or [])',source)
        self.assertNotIn('"MODAL_REGION": ",".join(MODAL_REGIONS or [])',source)

if __name__ == '__main__':
    unittest.main()
