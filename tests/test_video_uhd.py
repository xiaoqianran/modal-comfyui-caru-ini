"""Offline regression for opt-in UHD; no Torch/CUDA/Modal/network required."""
from pathlib import Path
import json
import unittest
from scripts.accept_video_chain import _accept_graph, UHD_WHEEL
from vendor_nodes.caru_video_uhd import crop_box, NODE_CLASS_MAPPINGS

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "workflows/custom-pika-relay-foley/video_pika_relay_foley_api.json"


class VideoUhdTests(unittest.TestCase):
    def test_only_scale_replaced(self):
        text = BASE.read_text(encoding="utf8")
        before, after = _accept_graph(text), _accept_graph(text, True)
        self.assertEqual(before, json.loads(text))
        self.assertEqual([key for key in before if before[key] != after[key]], ["uhd"])
        self.assertIn(after["uhd"]["class_type"], NODE_CLASS_MAPPINGS)
        self.assertEqual(after["uhd"]["inputs"], {"image":["relay_decode",0],
                                                  "width":3840,"height":2160})
        self.assertIn("#sha256=", UHD_WHEEL)
        self.assertIn("cu13", UHD_WHEEL)

    def test_image_build_precedes_runtime_mounts(self):
        source = (ROOT / "comfyui.py").read_text(encoding="utf8")
        build = source.index('os.getenv("COMFYUI_VIDEO_UHD_AB") == "1"')
        mounts = source.index('image = image.add_local_python_source("runtime_policy"')
        self.assertLess(build, mounts)
        self.assertIn('hashlib.file_digest', source[build:mounts])
        self.assertIn('copy=True', source[build:mounts])
        self.assertIn('WORKFLOW == "custom-pika-relay-foley"', source[build-100:mounts])

    def test_rejects_incompatible_baseline(self):
        graph = json.loads(BASE.read_text(encoding="utf8"))
        graph["uhd"]["inputs"]["crop"]="disabled"
        with self.assertRaises(ValueError):
            _accept_graph(json.dumps(graph), True)

    def test_comfy_center_crop(self):
        self.assertEqual(crop_box(2688,1536,3840,2160),(0,12,2688,1524))
        self.assertEqual(crop_box(9,5,6,6),(2,0,7,5))
        self.assertEqual(crop_box(7,4,7,4),(0,0,7,4))
        self.assertEqual(crop_box(6,3,3,3),(2,0,4,3))
        with self.assertRaises(ValueError):
            crop_box(0,1,2,3)
