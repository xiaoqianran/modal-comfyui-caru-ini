"""Offline migration boundary: source pins, cache contract and explicit execution."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from chain3d import app3d, prepare_cache, worker3d

ROOT=Path(__file__).resolve().parents[1]


class MigrationTests(unittest.TestCase):
    def command(self,*args):
        out=subprocess.check_output([sys.executable,*args],cwd=ROOT,text=True,encoding="utf-8")
        return json.loads(next(line[5:] for line in out.splitlines() if line.startswith("PLAN ")))

    def test_real_cli_default_is_offline_and_bounded(self):
        plan=self.command("chain3d/app3d.py","--gpu","--repeat","2")
        self.assertFalse(plan["execute"])
        self.assertTrue(plan["gpu_requested"])
        self.assertEqual(plan["repeat"],2)
        self.assertEqual(plan["gpu"]["gpu"],"RTX-PRO-6000")
        self.assertEqual(plan["gpu"]["memory"],98304)
        self.assertEqual(plan["gpu"]["retries"],0)
        self.assertEqual(plan["gpu"]["min_containers"],0)
        self.assertEqual(plan["mount_subpath"],"/inference")
        self.assertFalse(plan["experimental_packed"])
        self.assertEqual(plan["locked_files"],55)
        self.assertEqual(plan["locked_bytes"],80270088510)
        self.assertTrue(any("require-hashes" in s and "sagegp" in s for s in plan["build_commands"]))

    def test_cache_cli_no_duplicate_namespace(self):
        plan=self.command("chain3d/prepare_cache.py")
        self.assertFalse(plan["execute"])
        self.assertFalse(plan["download"])
        self.assertEqual(plan["cache_root"],"/data/shared-hf")
        self.assertEqual(plan["service_cache"],"/data/models/wangp-vecshape")
        self.assertEqual(plan["files"],55)

    def test_source_manifest_detects_tampered_dependency(self):
        manifest=app3d.verify_sources()
        self.assertEqual(len(manifest),64)
        with tempfile.TemporaryDirectory() as tmp:
            native=Path(tmp)/"native"
            shutil.copytree(app3d.NATIVE,native)
            with patch.object(app3d,"NATIVE",native):
                self.assertEqual(app3d.verify_sources(),manifest)
                p=native/"build_pins.py"
                p.write_bytes(p.read_bytes()+b"\n# unexpected")
                with self.assertRaisesRegex(RuntimeError,"hash mismatch"):
                    app3d.verify_sources()

    def test_manifest_exact_weight_inventory_and_hash(self):
        spec,lock,_=prepare_cache.pinned_inputs()
        from runtime.config.model_cache import component_specs
        components=component_specs(spec)
        manifest={"models":[dict(repo_id=c["model"],revision=c["revision"],
                    files={k:{"size":v["size"],"sha256":v["sha256"]} for k,v in lock[name].items()})
                for name,c in components.items()]}
        self.assertEqual(set(prepare_cache.verify_manifest(spec,lock,manifest)),set(lock))
        model=manifest["models"][0]
        file="direct3d_v3_bf16.safetensors"
        model["files"][file]["sha256"]="0"*64
        with self.assertRaisesRegex(ValueError,"hash/size"):
            prepare_cache.verify_manifest(spec,lock,manifest)

    def test_zip_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            local=root/"local"
            bad=root/"bad.zip"
            with zipfile.ZipFile(bad,"w") as z:
                z.writestr("../escaped",b"not a cache")
            with patch.object(worker3d,"LOCAL",local):
                worker3d.restore_cache(bad)
            self.assertFalse((root/"escaped").exists())
            self.assertEqual(list(local.iterdir()),[])

    def test_direct_worker_rejects_missing_reference_before_work(self):
        with patch.object(worker3d,"server") as server,patch.object(worker3d,"cache_path") as cache:
            with self.assertRaises(TypeError):
                worker3d.check()
            with self.assertRaises(TypeError):
                worker3d.run({})
            for invalid in (None,b"", "historical/reference.png"):
                with self.subTest(invalid=invalid):
                    with self.assertRaisesRegex(ValueError,"Explicit nonempty RGBA"):
                        worker3d.check(invalid)
                    with self.assertRaisesRegex(ValueError,"Explicit nonempty RGBA"):
                        worker3d.run({},invalid)
            server.assert_not_called()
            cache.assert_not_called()

    def test_direct_worker_runs_image_validation_before_server(self):
        from types import SimpleNamespace
        fake=SimpleNamespace(check_image=lambda _: (_ for _ in ()).throw(ValueError("bad image")))
        with patch.dict(sys.modules,{"wangp_runner":fake}),patch.object(worker3d,"server") as server,patch.object(worker3d,"cache_path") as cache:
            with self.assertRaisesRegex(ValueError,"bad image"):
                worker3d.check(b"invalid PNG")
            with self.assertRaisesRegex(ValueError,"bad image"):
                worker3d.run({},b"invalid PNG")
            server.assert_not_called()
            cache.assert_not_called()

    def test_stale_receipt_is_refused_before_work(self):
        from types import SimpleNamespace
        fake=SimpleNamespace(check_image=lambda _: "same")
        with patch.dict(sys.modules,{"wangp_runner":fake}),patch.dict("os.environ",
                {"CHAIN_SOURCE_SHA":"current","CHAIN_COMFY_SOURCE":"graph"}):
            with self.assertRaisesRegex(RuntimeError,"proof mismatch"):
                worker3d.run({"status":"passed","input":"same","source_sha":"stale",
                              "comfy_source":"graph","fingerprint":"same"},b"data")

    def test_modal_app_registration_without_hydrating(self):
        try:
            import modal
        except ImportError:
            self.skipTest("Requires local SDK for lazy image construction; no cloud execution")
        app,cpu,gpu=app3d.build_app(app3d.runtime_identity(app3d.verify_sources()))
        self.assertEqual(app.name,app3d.APP_NAME)
        self.assertIsNone(app.app_id)

if __name__=="__main__": unittest.main()
