import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fvdb_mesh import worldmirror2_sandbox as controller
from fvdb_mesh import worldmirror2_sandbox_worker as worker


class RegionalPolicyTests(unittest.TestCase):
    def test_excluded_region_fails_before_import_or_download(self):
        with patch.dict("os.environ",{"MODAL_REGION":"us-east"}):
            with self.assertRaisesRegex(RuntimeError,"unexpected placement"):
                worker.main("run")

    def test_broad_region_fails_closed(self):
        with patch.dict("os.environ",{"MODAL_REGION":"ap"}):
            with self.assertRaisesRegex(RuntimeError,"unexpected placement"):
                worker.main("run")

    def test_gpu_controller_requires_explicit_local_gate(self):
        with patch.dict(sys.modules,{"modal":SimpleNamespace()}):
            with self.assertRaisesRegex(ValueError,"explicit licensed region"):
                controller.run("accept")


if __name__=="__main__":
    unittest.main()
