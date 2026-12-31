import json
from pathlib import Path
import tempfile
import unittest

from scripts import world_orbit as w


class OrbitTests(unittest.TestCase):
    def test_graph_uses_one_adapter_and_no_audio(self):
        g = json.loads((w.GRAPH_DIR / "orbit_api.json").read_text())
        get = lambda key: g[key]["inputs"]
        self.assertEqual(get("condition")["first_frame"], get("condition")["last_frame"])
        self.assertEqual([get("condition")[k] for k in ("width", "height", "length")], [768, 768, 73])
        self.assertEqual([get("schedule")["steps"], get("orbit")["strength_model"]], [28, 1])
        self.assertEqual(g["guide"]["class_type"], "BasicGuider")
        self.assertEqual(g["frames"]["class_type"], "SaveImage")
        self.assertFalse(any("Audio" in n["class_type"] for n in g.values()))
        models = json.loads((w.GRAPH_DIR / "models.json").read_text())["models"]
        self.assertEqual({x["filename"].split("/")[-1] for x in models},
                         {get("base")["unet_name"], get("clip")["clip_name"],
                          get("vae")["vae_name"], get("orbit")["lora_name"]})
        self.assertIn("_pruned_int8_", get("base")["unet_name"])
        self.assertEqual(len(models), 4)
        for x in models:
            self.assertRegex(x["revision"], "^[a-f0-9]{40}$")
            self.assertRegex(x["sha256"], "^[a-f0-9]{64}$")

    def test_16_even_phases_exclude_duplicate_end(self):
        ids = w.indices()
        self.assertEqual((len(set(ids)), ids[0]), (16, 0))
        self.assertLess(ids[-1], 72)
        self.assertLessEqual(max(b-a for a, b in zip(ids, ids[1:]+[72])), 5)

    def test_select_and_refuse_duplicate_sequence(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "src"
            source.mkdir()
            image = Image.new("RGB", (768, 768))
            for i in range(73):
                image.putpixel((0, 0), (i % 72, 0, 0))
                image.save(source / f"frames_{i+1:05}_.png", compress_level=1)
            out = Path(tmp) / "views"
            receipt = w.select_views(source, out)
            self.assertEqual(len(list(out.glob("*.png"))), 16)
            self.assertEqual(receipt["frames"][-1]["index"], 67)
            with self.assertRaises(FileExistsError):
                w.select_views(source, out)
            (source / "frames_00005_.png").write_bytes((source / "frames_00001_.png").read_bytes())
            failed = Path(tmp) / "bad"
            with self.assertRaisesRegex(ValueError, "duplicate"):
                w.select_views(source, failed)
            self.assertFalse(failed.exists())

    def test_rejects_incomplete_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaisesRegex(ValueError, "73"):
                w.select_views(folder, folder / "tmp")
            tiny = folder / "empty.ply"
            tiny.write_bytes(b"ply\nelement vertex 1\nend_header\n")
            with self.assertRaises(ValueError):
                w.ply_vertices(tiny)

    def test_baseline_not_axis_std_or_absolute_offset(self):
        import numpy as np
        cams = np.repeat(np.eye(4)[None], 16, axis=0)
        cams[:, :3, 3] = [3, -7, 1]
        self.assertFalse(w.camera_baseline(cams, 5)["nondegenerate_translation_candidate"])
        cams[-1, 0, 3] += 0.5
        first = w.camera_baseline(cams, 5)
        self.assertTrue(first["nondegenerate_translation_candidate"])
        self.assertAlmostEqual(first["baseline_depth_ratio"], 0.1)
        cams[:, :3, 3] *= 20
        self.assertAlmostEqual(w.camera_baseline(cams, 100)["baseline_depth_ratio"], 0.1)
        cams[0, 0, 0] = -1
        with self.assertRaisesRegex(ValueError, "rigid"):
            w.camera_baseline(cams, 100)

    def test_open_trajectory_samples_endpoint(self):
        ids = w.indices(closed=False)
        self.assertEqual((ids[0], ids[-1], len(set(ids))), (0, 72, 16))

    def test_camera_motion_uses_only_one_adapter_and_no_closed_endpoint(self):
        orbit, baseline = w.profile_files()
        moving, profile = w.profile_files("camera-motion")
        self.assertIn("last_frame", orbit["condition"]["inputs"])
        self.assertNotIn("last_frame", moving["condition"]["inputs"])
        self.assertEqual(baseline["models"][:-1], profile["models"][:-1])
        self.assertTrue(moving["condition"]["inputs"]["prompt"].startswith("camera motion"))
        self.assertEqual(len(profile["models"]), 4)
        self.assertEqual(profile["models"][-1]["filename"], moving["orbit"]["inputs"]["lora_name"])

    def test_node_schema_contract(self):
        from scripts.world_orbit_sandbox_worker import verify_schema
        graph = {"source":{"class_type":"LoadImage","inputs":{"image":"ref.png"}}}
        schema = {"LoadImage":{"input":{"required":{"image":[]}}}}
        verify_schema(graph, schema)
        with self.assertRaisesRegex(ValueError, "missing native"):
            verify_schema(graph, {})
        graph["source"]["inputs"]["unknown"] = 1
        with self.assertRaisesRegex(ValueError, "schema mismatch"):
            verify_schema(graph, schema)
