"""CPU contract tests for the custom video chain; no remote calls."""
import importlib.util
import json
from pathlib import Path
import tempfile
import shutil
import subprocess
import unittest
from unittest.mock import Mock
import batch_run

ROOT=Path(__file__).resolve().parents[1]
FLOW=ROOT/"workflows/custom-pika-relay-foley"
SOURCE=ROOT/"vendor_nodes/hunyuan_foley_frames/__init__.py"
spec=importlib.util.spec_from_file_location("foley_frames",SOURCE)
foley=importlib.util.module_from_spec(spec)
spec.loader.exec_module(foley)

class VideoChainTests(unittest.TestCase):
    def graphs(self):
        return [json.loads(p.read_text(encoding="utf8")) for p in FLOW.glob("*api.json")]

    def test_json_rpc_receipt_without_torch(self):
        from scripts.accept_video_chain import _wire_result

        class TorchVersionLike(str):
            pass

        wire = _wire_result({"torch": TorchVersionLike("2.15.0+cu134"),
                             "ok": True, "title": "拟音"})
        self.assertIs(type(wire), str)
        result = json.loads(wire)
        self.assertIs(type(result["torch"]), str)
        self.assertEqual(result, {"torch": "2.15.0+cu134", "ok": True, "title": "拟音"})

    def test_graph_links_and_quality(self):
        self.assertEqual(len(self.graphs()),3)
        for graph in self.graphs():
            batch_run._validate_graph(graph,{})
            self.assertEqual(graph["140:131"]["inputs"]["length"],124)
            self.assertEqual(graph["140:131"]["inputs"]["width"],1344)
            self.assertEqual(graph["140:131"]["inputs"]["height"],768)
            self.assertEqual(graph["140:128"]["inputs"]["type"],"minimax")
            self.assertIn("_bf16",graph["140:128"]["inputs"]["clip_name"])
            self.assertEqual(graph["140:143"]["inputs"]["sigmas"],"1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0")
            self.assertEqual(graph["relay_condition"]["inputs"]["images"],["140:122",0])
            self.assertEqual(graph["relay_decode"]["inputs"]["images"],["140:122",0])
            self.assertEqual(graph["relay_sampler"]["inputs"]["steps"],1)
            self.assertEqual(graph["foley"]["inputs"]["images"],["relay_decode",0])
            self.assertEqual(graph["foley"]["inputs"]["expected_frames"],124)
            self.assertEqual(graph["foley"]["inputs"]["fps"],graph["video"]["inputs"]["fps"])
            self.assertEqual(graph["video"]["inputs"]["codec"],"none")
            self.assertEqual(graph["video"]["inputs"]["audio"],["foley",0])
            self.assertEqual(graph["uhd"]["inputs"]["width"],3840)
            self.assertEqual(graph["uhd"]["inputs"]["height"],2160)
            self.assertFalse(any(n["class_type"] in ("VAEDecodeAudio","LoadVideo") for n in graph.values()))
            self.assertEqual(graph["final"]["inputs"]["format.codec.encoding.crf"],18.0)

    def test_cache_complete(self):
        config=json.loads((FLOW/"models.json").read_text(encoding="utf8"))
        self.assertTrue(config["disable_highvram"])
        self.assertEqual(config["gpu"],"B200+")
        self.assertEqual(config["comfy_version"],"v0.50.0")
        self.assertEqual(config["runtime"]["snapshot"],"off")
        available={}
        for m in config["models"]:
            self.assertRegex(m["revision"],r"^[0-9a-f]{40}$")
            key=m["model_dir"]+"/"+Path(m["filename"]).name
            self.assertNotIn(key,available)
            available[key]=m
        for key,names in foley.REQUIRED.items():
            for name in names:
                self.assertIn(f"hunyuan_foley/{key}/{name}",available)
        for graph in self.graphs():
            for n in graph.values():
                inp=n["inputs"]
                for field,directory in (("unet_name","diffusion_models"),("clip_name","text_encoders"),
                                         ("vae_name","vae"),("lora_name","loras")):
                    if field in inp:
                        self.assertIn(directory+"/"+inp[field],available)

    def test_frame_mapping(self):
        import math
        for target in (8,25):
            indices=foley.frame_indices(124,24,target)
            self.assertEqual(len(indices),math.ceil(124/24*target))
            self.assertEqual(indices[0],0)
            self.assertLessEqual(indices[-1],123)
            self.assertEqual(indices,sorted(indices))
        self.assertEqual(foley.frame_indices(24,24,24),list(range(24)))
        for args in ((0,24,25),(1,24,25),(361,24,25),(24,0,25),(24,float("nan"),25)):
            with self.assertRaises(ValueError):
                foley.frame_indices(*args)

    def test_offline_cache_required(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with self.assertRaisesRegex(RuntimeError,"cache incomplete"):
                foley.validate_paths(root)
            for key,names in foley.REQUIRED.items():
                for name in names:
                    path=root/key/name
                    path.parent.mkdir(exist_ok=True,parents=True)
                    path.write_bytes(b"fixture")
            self.assertEqual(foley.validate_paths(root),root)
            (root/"xl/config_xl.yaml").write_bytes(b"")
            with self.assertRaisesRegex(RuntimeError,"config_xl"):
                foley.validate_paths(root)

    def test_hf_local_only(self):
        cls=Mock()
        fn=foley._local_hf(cls,"expected/repo",Path("local"))
        fn.from_pretrained("expected/repo")
        cls.from_pretrained.assert_called_once_with("local",local_files_only=True,trust_remote_code=False)
        with self.assertRaises(RuntimeError):
            fn.from_pretrained("other/repo")

    def test_real_task_offline_schema_and_execution_gate(self):
        task_path=ROOT/"tasks/026-pika-relay-foley-demo.json"
        task=json.loads(task_path.read_text(encoding="utf8"))
        step=task["steps"][0]
        graph=json.loads((ROOT/step["workflow"]).read_text(encoding="utf8"))
        settings=step["foreach"][0]["set"]
        batch_run._validate_graph(graph,settings)
        self.assertEqual(graph["final"]["class_type"],"SaveVideo")
        self.assertEqual(settings["final.filename_prefix"],"video/026_pika_relay_foley_stream")
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError,"offline-only"):
                batch_run._build_jobs(task["steps"],{"pika-relay-foley":"https://example.invalid"},
                                      ROOT,Path(folder),task_path.parent,run_name=task["name"])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"),"media CLI unavailable")
    def test_real_media_acceptance(self):
        from scripts.verify_video_chain import check
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"fixture.mp4"
            subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","color=c=black:s=320x192:r=24:d=2",
                            "-f","lavfi","-i","anullsrc=channel_layout=mono:sample_rate=48000",
                            "-t","2","-c:v","libx264","-c:a","aac",str(path)],check=True,timeout=30)
            result=check(path,width=320,height=192,frames=48)
            self.assertEqual(result["frames"],48)
            self.assertTrue(result["decode_verified"])
            with self.assertRaisesRegex(ValueError,"video size"):
                check(path)
            with self.assertRaisesRegex(ValueError,"frame count"):
                check(path,width=320,height=192,frames=49)

if __name__=="__main__":
    unittest.main()
