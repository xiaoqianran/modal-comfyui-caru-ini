"""Offline fail-closed gates for the newly recovered media workflows."""
import unittest
import json
from pathlib import Path
from runtime_policy import require_recovered_media_storage,resolve_compute_regions,resolve_ming_residency

class RecoveredMediaStorageTests(unittest.TestCase):
    def test_recovered_h3_persistent_route_is_closed(self):
        for workflow,config in (
            ("custom-pika-relay-foley",None),
            ("other-workflow",Path("workflows/custom-pika-relay-foley/models.json")),
        ):
            with self.assertRaisesRegex(RuntimeError,"offline-only"):
                require_recovered_media_storage(workflow,config)

    def test_other_workflow_defaults_and_world_gate_unchanged(self):
        require_recovered_media_storage("custom-ming-design-layer",Path("workflows/custom-ming-design-layer/models.json"))
        require_recovered_media_storage("custom-h3-orbit-worldmirror")
        self.assertEqual(json.loads(Path("workflows/custom-ming-design-layer/models.json").read_text(encoding="utf-8"))["comfy_version"],"v0.50.0")
        self.assertIsNone(resolve_compute_regions({}))
        self.assertEqual(resolve_compute_regions({"MODAL_COMPUTE_REGION":"jp,ap-south"}),["jp","ap-south"])
        self.assertEqual(resolve_ming_residency("custom-ming-design-layer","B200+",{"MING_RESIDENCY":"dual"}),"dual")
        with self.assertRaises(ValueError):
            resolve_ming_residency("custom-ming-design-layer","RTX-PRO-6000",{"MING_RESIDENCY":"dual"})

if __name__=="__main__":unittest.main()
