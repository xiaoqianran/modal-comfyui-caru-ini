"""Ming quality graph: CPU-only validation of workflow and author API adapter."""
import json
import importlib.util
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import batch_run
from vendor_nodes.ming_design_chain import (
    DESIGN, LAYER, SingleActiveModel, _layer_prompt, _native_layer_size, _ordered_layers,
    _validate_design, NODE_CLASS_MAPPINGS,
)

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / "workflows/custom-ming-design-layer"
TASK = ROOT / "tasks/026-002-20261230-ming-design-layer.json"


class MingWorkflowTests(unittest.TestCase):
    def test_model_manifest_is_complete_and_pinned(self):
        config = json.loads((WORKFLOW / "models.json").read_text())
        self.assertEqual(config["gpu"], "RTX-PRO-6000")
        self.assertTrue(config["disable_highvram"])
        self.assertEqual(config["runtime"]["snapshot"], "off")
        files = {}
        destination = set()
        expected = {
            "inclusionAI/Ming-Image-0.2-Design":
                ("3538f4c311cf8f5256d631ddb7f47793f741aa2e", DESIGN, 5),
            "inclusionAI/Ming-Image-0.2-Design-Layer":
                ("8cee63bf56703672f8a3a3b0a92fb34b9424d1ec", LAYER, 9),
        }
        for item in config["models"]:
            rev, kind, _ = expected[item["repo_id"]]
            self.assertEqual(item["revision"], rev)
            self.assertEqual(
                Path(item["model_dir"]) / Path(item["filename"]).name,
                Path("ming-image") / kind / item["filename"],
            )
            target = (item["model_dir"], Path(item["filename"]).name)
            self.assertNotIn(target, destination)
            destination.add(target)
            files.setdefault(item["repo_id"], set()).add(item["filename"])
        self.assertEqual(len(config["models"]), 66)
        for repo, (_, _, dit_count) in expected.items():
            self.assertEqual(len([f for f in files[repo] if f.startswith("mllm/model-")]), 7)
            self.assertEqual(len([f for f in files[repo] if f.startswith("connector/model-")]), 2)
            self.assertEqual(len([f for f in files[repo] if f.startswith("transformer/diffusion_pytorch_model-")]), dit_count)
            self.assertTrue({"config.json", "mllm/tokenizer.json", "mllm/config.json",
                             "mllm/preprocessor_config.json", "scheduler/scheduler_config.json",
                             "vae/diffusion_pytorch_model.safetensors", "mlp/model.safetensors"} <= files[repo])

    def test_actual_runner_build_job_with_combined_graph(self):
        task = json.loads(TASK.read_text())
        self.assertEqual(task["name"], TASK.stem)
        with tempfile.TemporaryDirectory() as tmp:
            jobs, _ = batch_run._build_jobs(task["steps"], {"ming": "http://fixture.invalid"},
                                           ROOT, Path(tmp), TASK.parent, TASK.stem)
        self.assertEqual(len(jobs), 1)
        job = next(iter(jobs.values()))
        graph = job["graph"]
        self.assertEqual(graph["10"]["class_type"], "Ming02DesignBF16")
        self.assertEqual(graph["10"]["inputs"]["width"], 2048)
        self.assertEqual(graph["10"]["inputs"]["height"], 2048)
        self.assertEqual(graph["20"]["class_type"], "Ming02DesignLayerBF16")
        self.assertEqual(graph["20"]["inputs"]["num_layers"], 4)
        self.assertEqual(graph["20"]["inputs"]["image"], ["10", 0])
        self.assertEqual(graph["30"]["inputs"]["images"], ["10", 0])
        self.assertEqual(graph["40"]["inputs"]["images"], ["20", 0])
        self.assertEqual(job["output_nodes"], ["30", "40"])
        for node in ("10", "20"):
            cls = NODE_CLASS_MAPPINGS[graph[node]["class_type"]]
            self.assertEqual(set(graph[node]["inputs"]), set(cls.INPUT_TYPES()["required"]))

    def test_runner_native_collection_keeps_original_and_all_four_layers(self):
        task = json.loads(TASK.read_text())
        names = ["design_00001_.png"] + [f"layer_{i:05}_.png" for i in range(1, 5)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph_path = root / task["steps"][0]["workflow"]
            graph_path.parent.mkdir(parents=True)
            graph_path.write_bytes((ROOT / task["steps"][0]["workflow"]).read_bytes())
            endpoint = root / "endpoints.json"
            endpoint.write_text('{"ming":"http://fixture.invalid"}', encoding="utf-8")
            def request(url, *args, **kwargs):
                self.assertTrue(url.endswith("/prompt"))
                return b'{"prompt_id":"fixture"}'
            def history(base, path):
                return {"fixture": {"outputs": {
                    "30": {"images": [{"filename": names[0]}]},
                    "40": {"images": [{"filename": name} for name in names[1:]]},
                }}}
            def download(base, item, target):
                target.write_bytes(item["filename"].encode("ascii"))
                return batch_run._file_evidence(target)
            with patch.object(batch_run, "request", side_effect=request), \
                 patch.object(batch_run, "get_json", side_effect=history), \
                 patch.object(batch_run, "download", side_effect=download):
                result = batch_run.run_task(TASK, endpoint, root / "output", timeout=10)
            status = json.loads(next(result.rglob("status.json")).read_text(encoding="utf-8"))
            self.assertEqual(status["status"], "completed")
            self.assertEqual([item["filename"] for item in status["remote_files"]], names)
            self.assertEqual(sorted(p.name for p in result.rglob("*.png")), sorted(names))
    def test_independent_stage_graphs(self):
        for fname, expected in (
            ("ming_design_api.json", {"Ming02DesignBF16", "SaveImage"}),
            ("ming_layer_api.json", {"LoadImage", "Ming02DesignLayerBF16", "SaveImage"}),
        ):
            graph = json.loads((WORKFLOW / fname).read_text())
            self.assertEqual({v["class_type"] for v in graph.values()}, expected)
            batch_run._validate_graph(graph, {}, None)

    def test_image_build_scoped_to_ming(self):
        source = (ROOT / "comfyui.py").read_text(encoding="utf-8")
        self.assertIn('if WORKFLOW == "custom-ming-design-layer":', source)
        self.assertIn("041945f5c36d20cbf0fc6debc0a810a747e19644", source)
        self.assertIn("--only-binary=:all:", source)
        self.assertIn("--constraint /tmp/ming-torch-constraints.txt", source)
        self.assertIn("assert callable(infer.run_generation)", source)


class MingAdapterTests(unittest.TestCase):
    def test_single_active_cache_hits_and_releases_before_switch(self):
        events = []
        def load(kind):
            events.append(("load", kind))
            return object()
        cache = SingleActiveModel(load, lambda: events.append(("release", cache.kind)))
        a = cache.get(DESIGN)
        self.assertIs(cache.get(DESIGN), a)
        b = cache.get(LAYER)
        self.assertIsNot(a, b)
        self.assertEqual(events, [("load", DESIGN), ("release", None), ("load", LAYER)])
        self.assertIs(cache.get(LAYER), b)

    def test_failed_load_never_marked_warm(self):
        loader = Mock(side_effect=[RuntimeError("load failed"), object()])
        cache = SingleActiveModel(loader, Mock())
        with self.assertRaisesRegex(RuntimeError, "load failed"):
            cache.get(DESIGN)
        self.assertIsNone(cache.kind)
        self.assertIsNone(cache.value)
        self.assertIsNotNone(cache.get(DESIGN))
        self.assertEqual(loader.call_count, 2)

    def test_native_layer_size_uses_author_resize_size_and_hw_order(self):
        ratio = Mock(return_value=([1024, 1024], (1024, 1024)))
        self.assertEqual(_native_layer_size((2048, 2048), ratio), (1024, 1024))
        ratio.assert_called_once_with(ori_h=2048, ori_w=2048, highres=1024)
        # Use resize_size, not the nearest diffusion canvas. H,W must be swapped.
        ratio = Mock(return_value=([864, 1152], (864, 1172)))
        self.assertEqual(_native_layer_size((2048, 1510), ratio), (1172, 864))
        ratio.assert_called_once_with(ori_h=1510, ori_w=2048, highres=1024)
    def test_layer_output_keeps_all_ordered_rgba_and_not_composite(self):
        composite = SimpleNamespace(mode="RGBA", size=(1024, 1024))
        layers = [SimpleNamespace(mode="RGBA", size=(1024, 1024), id=i) for i in range(4)]
        self.assertEqual(_ordered_layers([composite, *layers], 4, (1024, 1024)), layers)
        with self.assertRaises(RuntimeError):
            _ordered_layers(layers, 4, (1024, 1024))
        layers[1].mode = "RGB"
        with self.assertRaises(RuntimeError):
            _ordered_layers([composite, *layers], 4, (1024, 1024))
        layers[1].mode = "RGBA"
        layers[2].size = (2048, 2048)
        with self.assertRaises(RuntimeError):
            _ordered_layers([composite, *layers], 4, (1024, 1024))

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow optional in local test env")
    def test_native_ordered_rgba_png_roundtrip(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            source_size = (64, 32)
            composite = Image.new("RGBA", source_size, (1, 1, 1, 255))
            layers = [Image.new("RGBA", source_size, (i, 25, 50, 100+i)) for i in range(4)]
            ordered = _ordered_layers([composite, *layers], 4, source_size)
            for i, image in enumerate(ordered):
                filename = Path(tmp) / f"layer_{i+1:02}.png"
                image.save(filename, format="PNG")
                with Image.open(filename) as read:
                    self.assertEqual(read.mode, "RGBA")
                    self.assertEqual(read.size, source_size)
                    self.assertEqual(read.tobytes(), layers[i].tobytes())
    def test_prompt_count_conflict_or_implicit_default_rejected(self):
        def parser(text):
            return int(re.search(r"into (\d+)|Number of layers: (\d+)", text).group(1)
                       or re.search(r"Number of layers: (\d+)", text).group(1))
        api = SimpleNamespace(parse_num_layers=parser)
        self.assertEqual(_layer_prompt(api, "", 4), "Decompose this image into 4 layers.")
        explicit = "Number of layers: 4\nForeground; text; sky; background."
        # Different parser fixture for the author's Number of layers syntax.
        api.parse_num_layers = lambda _: 4
        self.assertEqual(_layer_prompt(api, explicit, 4), explicit)
        for invalid in ("Number of layers: 3", "arbitrary prompt",
                        "Number of layers: 4\nDecompose this image into 3 layers."):
            with self.assertRaises(ValueError):
                _layer_prompt(api, invalid, 4)
        with self.assertRaises(ValueError):
            _layer_prompt(api, "", True)

    def test_design_resolution_guard(self):
        _validate_design("art", 2048, 2048)
        _validate_design("art", 2560, 1440)
        for prompt, width, height in (("", 2048, 2048), ("art", 2560, 2560),
                                      ("art", 1234, 1234), ("art", 512, 2560)):
            with self.assertRaises(ValueError):
                _validate_design(prompt, width, height)


if __name__ == "__main__":
    unittest.main()
