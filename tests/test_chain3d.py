"""Offline verification of ComfyUI API graph links and staged handoff."""
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / "chain3d"
spec = importlib.util.spec_from_file_location("caru_chain", ROOT / "nodes.py")
nodes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nodes)


class ChainGraphTests(unittest.TestCase):
    def test_stages_keep_cached_inputs(self):
        old = {}
        for name in ("01_shape", "02_direct", "03_supra", "merged"):
            graph = json.loads((ROOT / (name + ".json")).read_text())
            active = {}
            for key, node in graph.items():
                cls = nodes.NODE_CLASS_MAPPINGS[node["class_type"]]
                if not getattr(cls, "OUTPUT_NODE", False):
                    active[key] = node
                for field, value in node["inputs"].items():
                    want = cls.INPUT_TYPES()["required"][field][0]
                    if isinstance(value, list):
                        source = nodes.NODE_CLASS_MAPPINGS[graph[value[0]]["class_type"]]
                        self.assertIn(want, ("*", source.RETURN_TYPES[value[1]]))
                    else:
                        self.assertEqual(want, "STRING")
            for key in old:
                self.assertEqual(old[key], active[key])
            old = active
        self.assertEqual(len(old), 3)

    def test_mesh_stays_in_same_worker(self):
        with patch.object(nodes, "_session", None), patch.object(nodes, "Session") as worker:
            instance = worker.return_value
            instance.call.return_value = {"ok": True}
            shape, = nodes.Shape().execute("reference.png")["result"]
            mesh, = nodes.Direct().execute(shape)["result"]
            self.assertIs(mesh, instance)
            self.assertEqual(nodes.Texture().execute(mesh)["result"], ("result.glb",))
            self.assertEqual([x.args[0] for x in instance.call.call_args_list],
                             ["vecshape", "direct11", "supra"])
