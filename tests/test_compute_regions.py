"""Offline scheduling and boundary tests. No Modal deployment or containers."""
import argparse
from contextlib import nullcontext
from types import SimpleNamespace
import sys
import io
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from runtime_policy import resolve_compute_regions
from scripts import world_regions as regions
from scripts import image_to_world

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


class RestrictedWorldRegionTests(unittest.TestCase):
    def test_default_is_only_allowed_pool_not_global(self):
        with patch.dict("os.environ",{},clear=True):
            expected=("jp","ap-southeast","ap-south","au","in","ca")
            self.assertEqual(regions.world_regions(),expected)
            self.assertEqual(regions.modal_region(expected),list(expected))
        for val in ("", "ap", "global", "auto", "us", "uk", "eu", "kr", "ap-northeast", "jp,us"):
            with self.subTest(val=val), self.assertRaises(ValueError):
                regions.world_regions(val)

    def test_actual_location_and_alias_checked(self):
        self.assertEqual(regions.check_placement(("jp","ca"),"ca","p"),"ca")
        self.assertEqual(regions.check_placement(("jp","ap-southeast"),"ap-northeast",
                                                "CLOUD_PROVIDER_AWS"),"ap-northeast")
        for req,actual,provider in [
            (regions.DEFAULT,"ap","CLOUD_PROVIDER_AWS"),
            (regions.DEFAULT,"kr","CLOUD_PROVIDER_AWS"),
            (regions.DEFAULT,"us-east","CLOUD_PROVIDER_AWS"),
            (("ca",),"ap-northeast","CLOUD_PROVIDER_AWS"),
            (("jp",),"ap-northeast","unknown"),
        ]:
            with self.subTest(actual=actual),self.assertRaises(RuntimeError):
                regions.check_placement(req,actual,provider)

    def test_old_confirmation_never_widens(self):
        parser=argparse.ArgumentParser()
        regions.add_cli_args(parser)
        with patch.dict("os.environ",{},clear=True):
            args=parser.parse_args(["--confirm-licensed-jp-and-china-local"])
            self.assertEqual(regions.cli_regions(args),("jp",))
            self.assertFalse(regions.confirmed(args,regions.DEFAULT))
            args=parser.parse_args(["--confirm-licensed-regions-and-china-local"])
            self.assertEqual(regions.cli_regions(args),regions.DEFAULT)
            self.assertTrue(regions.confirmed(args,regions.DEFAULT))

    def test_worker_requires_scoped_request_and_rejects_ambiguous_region(self):
        with patch.dict("os.environ",{"MODAL_REGION":"jp"},clear=True),self.assertRaises(RuntimeError):
            regions.check_worker()
        with patch.dict("os.environ",{"MODAL_REGION":"ap","WORLD_COMPUTE_REGIONS":"jp,ca"},clear=True),self.assertRaises(RuntimeError):
            regions.check_worker()
        with patch.dict("os.environ",{"MODAL_REGION":"jp","WORLD_COMPUTE_REGIONS":"jp,ca"},clear=True):
            self.assertEqual(regions.check_worker(),"jp")

    def test_shared_runtime_submits_only_the_approved_candidates_and_terminates(self):
        fake = Mock(object_id="sb-test")
        create = Mock(return_value=fake)
        sdk = SimpleNamespace(
            App=SimpleNamespace(lookup=Mock(return_value="app")),
            Sandbox=SimpleNamespace(create=create),
            enable_output=nullcontext,
        )
        with patch.dict(sys.modules,{"modal":sdk}), \
             patch.object(image_to_world.h3,"image",return_value="code-only-image"), \
             patch.object(image_to_world.mirror,"image",return_value="base"):
            with image_to_world.shared_runtime(True,regions.DEFAULT) as sb:
                self.assertIs(sb,fake)
            self.assertEqual(create.call_args.kwargs["region"],list(regions.DEFAULT))
            self.assertEqual(create.call_args.kwargs["gpu"],"RTX-PRO-6000")
            fake.terminate.assert_called_once()

    def test_sandbox_gate_reads_actual_region_and_provider(self):
        fake=Mock()
        fake.exec.return_value.stdout.read.return_value="ap\nCLOUD_PROVIDER_AWS\n"
        fake.exec.return_value.wait.return_value=0
        with self.assertRaises(RuntimeError):
            regions.check_sandbox(fake,regions.DEFAULT)
        fake.exec.return_value.stdout.read.return_value="ap-northeast\nCLOUD_PROVIDER_AWS\n"
        self.assertEqual(regions.check_sandbox(fake,regions.DEFAULT),"ap-northeast")

    def test_real_plan_entrypoint_has_no_cloud_calls(self):
        with patch.dict("os.environ",{},clear=True),patch("sys.stdout",new_callable=io.StringIO) as buf:
            image_to_world.main(["plan"])
            self.assertIn("jp,ap-southeast,ap-south,au,in,ca",buf.getvalue())
        with patch.dict("os.environ",{},clear=True),patch("sys.stdout",new_callable=io.StringIO) as buf:
            image_to_world.main(["plan","--world-regions","ca"])
            self.assertIn("compute candidates: ca",buf.getvalue())


if __name__=="__main__":
    unittest.main()
