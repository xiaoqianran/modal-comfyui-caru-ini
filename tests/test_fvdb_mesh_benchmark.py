import tempfile
import unittest
from pathlib import Path

import numpy as np
from fvdb_mesh.benchmark import checked_scene, grid_scale, decode_opacity


class GeometryContract(unittest.TestCase):
    def data(self):
        pose = np.eye(4, dtype=np.float32)
        pose[0, 3] = 2.
        return dict(depth=np.full((1, 2, 2), 4.0, np.float32),
                    valid=np.ones((1, 2, 2), bool), rgb=np.zeros((1, 2, 2, 3), np.uint8),
                    c2w=pose[None], K=np.array([[[200.,0.,.5],[0.,200.,.5],[0.,0.,1.]]], np.float32))
    def check(self, data):
        with tempfile.TemporaryDirectory() as folder:
            fn = Path(folder)/"scene.npz"
            np.savez(fn, **data)
            return checked_scene(fn)
    def test_pixel_scale_and_mask(self):
        d=self.data()
        d["depth"][0,0]=[np.nan, -1]
        scene=self.check(d)
        self.assertEqual(scene["valid"].sum(),2)
        self.assertEqual(scene["depth"].sum(),8)
        voxel, margin = grid_scale(scene["depth"],scene["valid"],scene["K"])
        self.assertAlmostEqual(voxel,.02,places=6)
        self.assertAlmostEqual(margin,.06,places=6)
    def test_views_cannot_be_misaligned(self):
        d=self.data()
        d["valid"]=np.ones((1,1,1),bool)
        with self.assertRaises(ValueError): self.check(d)
    def test_left_handed_camera_is_rejected(self):
        d=self.data()
        d["c2w"][0,0,0]=-1
        with self.assertRaises(ValueError): self.check(d)
    def test_no_valid_depth_is_not_a_surface(self):
        d=self.data()
        d["valid"][:]=False
        with self.assertRaises(ValueError): self.check(d)

    def test_opacity_encoding_is_explicit_and_invertible(self):
        p = np.asarray([0., .01, .4, .99, 1.], dtype=np.float32)
        logits = decode_opacity(p, "worldmirror-linear", np)
        np.testing.assert_allclose(1. / (1. + np.exp(-logits)), p, atol=2e-6)
        self.assertIs(decode_opacity(p, "standard-logit", np), p)
        for bad in (-.2, 2., np.nan):
            with self.assertRaises(ValueError): decode_opacity(np.array([bad]), "worldmirror-linear", np)
        with self.assertRaises(ValueError): decode_opacity(p, "guess", np)