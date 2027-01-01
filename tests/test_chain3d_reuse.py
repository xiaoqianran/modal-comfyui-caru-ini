"""Isolation and cache lifecycle checks without Modal or CUDA."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock
import zipfile

from chain3d import worker3d as worker
from chain3d import nodes


class WorkerTests(unittest.TestCase):
    def test_same_worker_distinct_inputs(self):
        with patch.object(nodes, "_session", None), patch.object(nodes, "Session") as cls:
            session = cls.return_value
            session.process.poll.return_value = None
            session.call.return_value = {"ok":True}
            for job in ("a"*32,"b"*32):
                nodes.Shape().execute(job)
            cls.assert_called_once()
            self.assertEqual(session.call.call_count, 2)
            self.assertEqual([call.args[0] for call in session.stream.write.call_args_list],
                             [b"a"*32+b"\n",b"b"*32+b"\n"])

    def test_cache_roundtrip_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp)/"local"
            cache = Path(tmp)/"archive.zip"
            with patch.object(worker, "LOCAL", local), patch.dict("sys.modules", {"modal":Mock()}):
                worker.restore_cache(cache)
                file = local/"hash"/"kernel.cubin"
                file.parent.mkdir()
                file.write_bytes(b"cache")
                worker.save_cache(cache)
                file.unlink()
                worker.restore_cache(cache)
                self.assertEqual(file.read_bytes(), b"cache")
                cache.write_bytes(b"broken")
                worker.restore_cache(cache)
                self.assertFalse(file.exists())

    def test_failed_request_invalidates_server(self):
        fake = SimpleNamespace(check_image=lambda data:"test")
        proc = Mock()
        proc.poll.return_value = None
        with tempfile.TemporaryDirectory() as tmp, patch.dict("sys.modules", {"wangp_runner":fake}), \
                patch.dict("os.environ", {"CHAIN_SOURCE_SHA":"src","CHAIN_COMFY_SOURCE":"graph"}), \
                patch.object(worker,"ROOT",Path(tmp)), patch.object(worker,"_identity","cache"), \
                patch.object(worker,"_proc",proc), patch.object(worker,"_stack") as stack, \
                patch.object(worker,"collect",side_effect=RuntimeError("fail")):
            with self.assertRaisesRegex(RuntimeError,"fail"):
                worker.run(dict(status="passed",input="test",fingerprint="cache",source_sha="src",comfy_source="graph"), b"test")
            stack.close.assert_called_once()
            self.assertIsNone(worker._proc)
            self.assertEqual(list(Path(tmp).iterdir()), [])
