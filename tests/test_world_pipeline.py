import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
from scripts import image_to_world as pipeline


class PipelineTests(unittest.TestCase):
    @patch.object(pipeline, "shared_runtime")
    def test_pipeline(self, runtime):
        with TemporaryDirectory() as directory, patch.object(pipeline.h3, "run") as h, patch.object(pipeline.mirror, "run") as m:
            ref = Path(directory) / "source.png"
            out = Path(directory) / "run"
            Image.new("RGB", (768, 768)).save(ref)
            args = ["accept", "--reference", str(ref), "--output", str(out)]
            pipeline.main(["plan"])
            with self.assertRaises(SystemExit):
                pipeline.main(args)
            h.assert_not_called()
            m.assert_not_called()
            args.append("--confirm-licensed-jp-and-china-local")
            pipeline.main(args)
            self.assertEqual(h.call_args.kwargs["output"], out / "h3")
            m.assert_called_with("accept", inputs=out / "h3", output=out / "world", confirmed=True, sandbox=h.call_args.kwargs["sandbox"])
            m.reset_mock()
            h.side_effect = [None, RuntimeError("generation failed")]
            with self.assertRaises(RuntimeError):
                pipeline.main(args)
            m.assert_called_once_with("preflight", sandbox=runtime.return_value.__enter__.return_value)

    def test_one_gpu_released_on_failure(self):
        from unittest.mock import MagicMock
        modal = MagicMock()
        with patch.dict("sys.modules", {"modal": modal}), patch.object(pipeline.h3, "image"), patch.object(pipeline.mirror, "image"):
            with self.assertRaisesRegex(RuntimeError, "worker"):
                with pipeline.shared_runtime(True) as sandbox:
                    raise RuntimeError("worker")
            modal.Sandbox.create.assert_called_once()
            self.assertEqual(modal.Sandbox.create.call_args.kwargs["gpu"], "RTX-PRO-6000")
            sandbox.terminate.assert_called_once_with()
