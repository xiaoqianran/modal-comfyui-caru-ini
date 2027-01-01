"""Offline regression for the opt-in design-first pair, not a GPU benchmark."""
import itertools
import json
import tempfile
import unittest
from pathlib import Path

import batch_run
from vendor_nodes.ming_design_chain import DESIGN, LAYER, NODE_CLASS_MAPPINGS, SingleActiveModel


class MingPairTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        task = root / "tasks/026-003-20261230-ming-grouped-pair.json"
        with tempfile.TemporaryDirectory() as folder:
            jobs, _ = batch_run._build_jobs(json.loads(task.read_text())["steps"],
                                           {"ming": "http://fixture.invalid"},
                                           root, Path(folder), task.parent)
        self.assertEqual(len(jobs), 1)
        self.job = next(iter(jobs.values()))
        self.graph = self.job["graph"]

    def test_pair_barrier_passes_image_references_without_copy(self):
        a, b = object(), object()
        cls = NODE_CLASS_MAPPINGS[self.graph["15"]["class_type"]]
        first, second = getattr(cls(), cls.FUNCTION)(first=a, second=b)
        self.assertIs(first, a)
        self.assertIs(second, b)

    def test_real_task_preserves_each_seed_source_order_quality_and_output_names(self):
        for i in range(2):
            d = self.graph[str(10+i)]["inputs"]
            l = self.graph[str(21+i)]["inputs"]
            self.assertEqual((d["width"], d["height"], d["seed"]), (2048, 2048, 42+i))
            self.assertEqual((l["num_layers"], l["seed"], l["image"]), (4, 42+i, ["15", i]))
            self.assertEqual(self.graph[str(31+i)]["inputs"]["images"], [str(10+i), 0])
            self.assertEqual(self.graph[str(41+i)]["inputs"]["images"], [str(21+i), 0])
        self.assertEqual(self.graph["15"]["inputs"], {"first":["10",0], "second":["11",0]})
        names = [self.graph[n]["inputs"]["filename_prefix"].split("/")[-1]
                 for n in self.job["output_nodes"]]
        self.assertEqual(len(set(names)), 4)

    def test_either_model_order_within_stages_always_only_two_loads(self):
        deps = {n: {v[0] for v in node["inputs"].values() if isinstance(v, list)}
                for n, node in self.graph.items()}
        # Enumerate every legal schedule of the *actual* compute DAG, not the
        # serialized JSON order. SaveImage sinks do not alter the model cache.
        ids = [n for n in deps if self.graph[n]["class_type"] != "SaveImage"]
        count = 0
        for order in itertools.permutations(ids):
            if any(order.index(d) >= order.index(n) for n in ids for d in deps[n]):
                continue
            loaded = []
            def load(kind):
                loaded.append(kind)
                return object()
            cache = SingleActiveModel(load, lambda: None)
            for n in order:
                if n != "15":
                    cache.get(DESIGN if n in ("10","11") else LAYER)
            self.assertEqual(loaded, [DESIGN, LAYER])
            count += 1
        self.assertEqual(count, 4)
