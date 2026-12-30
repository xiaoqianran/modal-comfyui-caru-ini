"""Deterministic CPU coverage of the packed-window dispatch contract."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import sys

from chain3d.sparse_windows import partition, packed_windows


class WindowTests(unittest.TestCase):
    def test_mixed_and_shifted_partitions(self):
        for lengths in ([1, 127, 19, 401], [4096, 1], [63, 65, 127, 128]):
            ends = [0]
            for n in lengths:
                ends.append(ends[-1] + n)
            spans = list(zip(ends, ends[1:]))
            self.assertEqual(partition(spans, ends[-1]), (ends, max(lengths)))

    def test_bad_partition_fails_closed(self):
        for spans in ([], [(1,3)], [(0,1),(2,3)], [(0,2),(1,3)], [(0,0),(0,3)], [(0,4)]):
            with self.assertRaises(ValueError):
                partition(spans, 3)

    def test_fallback_and_restore_on_exception(self):
        class Windows:
            spans = [(0,1)]
            def attend(self, q, k, v):
                return "native"
        original = Windows.attend
        modules = {"torch":SimpleNamespace(),
                   "models.direct3d_v3":SimpleNamespace(dit=SimpleNamespace(Windows=Windows)),
                   "flash_attn":SimpleNamespace(flash_attn_varlen_func=None)}
        with patch.dict(sys.modules, modules):
            with self.assertRaisesRegex(RuntimeError, "abort"):
                with packed_windows() as stats:
                    self.assertEqual(Windows().attend(None,None,None), "native")
                    self.assertEqual(stats["fallback"],1)
                    raise RuntimeError("abort")
            self.assertIs(Windows.attend, original)

class ProjectionCacheTests(unittest.TestCase):
    def test_projection_scope_and_cleanup(self):
        import importlib.util
        from pathlib import Path
        from unittest.mock import Mock
        spec = importlib.util.spec_from_file_location("shape_service", Path(__file__).resolve().parents[1]/"chain3d"/"shape_service.py")
        service = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"torch": Mock(), "vecshape": Mock(), "vecshape_runner": Mock()}):
            spec.loader.exec_module(service)
        norm = Mock(side_effect=lambda x: object())
        project = Mock(side_effect=lambda x: object())
        field = SimpleNamespace(norm0=SimpleNamespace(forward=norm), key_value=SimpleNamespace(forward=project))
        def sample(field, features):
            def evaluate(x):
                return field.key_value.forward(field.norm0.forward(x))
            a = evaluate(features)
            self.assertIs(evaluate(features), a)
            self.assertIsNot(evaluate(object()), a)
            return a
        pipeline = SimpleNamespace(grid=SimpleNamespace(sample=sample))
        metrics = service.install_grid_cache(pipeline)
        shared = object()
        first = pipeline.grid.sample(field,shared)
        second = pipeline.grid.sample(field,shared)
        self.assertIsNot(first, second)
        self.assertEqual(metrics, {"hits":1, "misses":1})
        self.assertIs(field.norm0.forward,norm)
        self.assertIs(field.key_value.forward,project)
        project.side_effect = RuntimeError("abort")
        with self.assertRaisesRegex(RuntimeError,"abort"):
            pipeline.grid.sample(field,shared)
        self.assertIs(field.norm0.forward,norm)
        self.assertIs(field.key_value.forward,project)
