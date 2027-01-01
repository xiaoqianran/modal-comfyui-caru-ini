"""Offline fail-closed gates for the newly recovered media workflows."""
import unittest
import json
import tempfile
from unittest.mock import Mock, patch
import batch_run
import workflow_run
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

    def test_renamed_config_remains_blocked(self):
        original=Path("workflows/custom-pika-relay-foley/models.json")
        config=json.loads(original.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as folder:
            copied=Path(folder)/"unrelated.json"
            copied.write_text(json.dumps(config),encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError,"offline-only"):
                require_recovered_media_storage("unrelated",copied)
            with self.assertRaisesRegex(RuntimeError,"offline-only"):
                require_recovered_media_storage("unrelated",config=config)
        # H3-only manifests are outside this recovered-chain guard's scope.
        require_recovered_media_storage("existing-h3",config={"models":[{"repo_id":"Comfy-Org/MiniMax-H3"}]})

    def test_native_and_durable_aliased_graph_never_publish(self):
        graph_path=Path("workflows/custom-pika-relay-foley/video_pika_relay_foley_api.json")
        graph=json.loads(graph_path.read_text(encoding="utf-8"))
        original_settings={"final.filename_prefix":"video/example"}
        batch_run._validate_graph(graph,original_settings)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/"copied.json").write_text(json.dumps(graph),encoding="utf-8")
            (root/"endpoints.json").write_text(json.dumps({"alias":"https://example.invalid"}),encoding="utf-8")
            step={"id":"video","workflow":"copied.json","endpoint":"alias","set":original_settings}
            with self.assertRaisesRegex(RuntimeError,"offline-only"):
                batch_run._build_jobs([step],{"alias":"https://example.invalid"},root,root/"out",root)
            step.update(execution="durable",delivery={"volume":"test","version":"test"})
            task=root/"task.json"
            task.write_text(json.dumps({"name":"test","steps":[step]}),encoding="utf-8")
            with patch("storage.execution_client.DurableClient") as client:
                volume=Mock()
                with self.assertRaisesRegex(RuntimeError,"offline-only"):
                    workflow_run.prepare(task,root/"endpoints.json",volume=volume)
                client.assert_not_called()
                self.assertEqual(volume.mock_calls,[])
            self.assertFalse((root/"out").exists())

    def test_endpoint_alias_and_resume_checks(self):
        harmless={"1":{"class_type":"SaveImage","inputs":{}}}
        with self.assertRaisesRegex(RuntimeError,"offline-only"):
            require_recovered_media_storage(graph=harmless,endpoint="https://workspace--custom-pika-relay-foley.modal.run")
        graph=json.loads(Path("workflows/custom-pika-relay-foley/video_pika_relay_foley_api.json").read_text(encoding="utf8"))
        plan={"jobs":[{"step":"v","job":"main","graph":"graph","base":"https://example.invalid","endpoint":"alias"}],"graphs":{"graph":graph}}
        with patch("storage.workflow.job_identity",return_value=("intent","ident")):
            with self.assertRaisesRegex(RuntimeError,"offline-only"):
                workflow_run._build_run_jobs(plan,"run",Path("out"))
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
