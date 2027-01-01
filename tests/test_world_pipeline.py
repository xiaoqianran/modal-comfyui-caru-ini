import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
from scripts import image_to_world as pipeline


class PipelineTests(unittest.TestCase):
    def test_pipeline(self):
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
            m.assert_called_with("accept", inputs=out / "h3", output=out / "world", confirmed=True)
            m.reset_mock()
            h.side_effect = [None, RuntimeError("generation failed")]
            with self.assertRaises(RuntimeError):
                pipeline.main(args)
            m.assert_called_once_with("preflight")
