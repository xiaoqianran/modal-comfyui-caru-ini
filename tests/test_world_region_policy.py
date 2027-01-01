import os
import unittest
from unittest.mock import patch
from scripts.world_region_policy import placement_options, require_region, selected_regions

class PlacementPolicyTests(unittest.TestCase):
    def test_default_and_alias(self):
        with patch.dict(os.environ, WORLD_REGIONS="jp,ca,ap-south"):
            self.assertEqual(placement_options()["region"], ["jp","ca","ap-south"])
            for actual in ["ap-northeast","ca","ap-south"]:
                self.assertEqual(require_region(actual), actual)
            for actual in ["us-east","eu-west","kr","uk","ap",None,"ap-southeast"]:
                with self.assertRaises(RuntimeError):
                    require_region(actual)
    def test_invalid_selection(self):
        for region in ["ap","us","eu","kr","uk",""]:
            with patch.dict(os.environ, WORLD_REGIONS=region):
                with self.assertRaises(ValueError):
                    selected_regions()
