import tempfile
import unittest
from pathlib import Path

import numpy as np
from fvdb_mesh.native_baselines import bundle
from fvdb_mesh.benchmark import checked_scene

class NativeBaselines(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out=Path(self.tmp.name)/"scene.npz"
        self.z=np.full((2,3,4), 2.,np.float32)
        self.c=np.ones_like(self.z)
        self.rgb=np.arange(72,dtype=np.uint8).reshape(2,3,4,3)
        self.E=np.broadcast_to(np.eye(4),(2,4,4)).copy()
        self.E[1,:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]]
        self.E[1,:3,3]=[1,2,3]
        self.K=np.broadcast_to([[3,0,1.5],[0,3,1],[0,0,1]],(2,3,3)).copy()

    def save(self,**kw):
        return bundle(self.z,self.c,self.rgb,self.E,self.K,self.out,**kw)

    def test_vggt_three_rows_and_depth(self):
        self.E=self.E[:,:3,:]
        self.assertEqual(self.save(), [2,3,4])
        scene=checked_scene(self.out)
        np.testing.assert_array_equal(scene["c2w"][1,:3,3], [-2,1,-3])
        np.testing.assert_array_equal(scene["depth"], self.z)
        np.testing.assert_array_equal(scene["rgb"], self.rgb)
        np.testing.assert_array_equal(scene["K"],self.K)

    def test_da3_sky_confidence_depth(self):
        self.z[0,0,0]=np.nan; self.c[1,0,1]=0
        sky=np.zeros_like(self.z,bool);sky[:,1,1]=True
        self.save(sky=sky,min_conf=.1)
        out=checked_scene(self.out)
        self.assertFalse(out["valid"][0,0,0] or out["valid"][1,0,1] or out["valid"][:,1,1].any())
        self.assertEqual(out["valid"].sum(),20)
        with self.assertRaises(FileExistsError): self.save()

    def test_reject_nonrigid(self):
        self.E[0,0,0]=1.3
        with self.assertRaises(ValueError): self.save()
        self.assertFalse(self.out.exists())

    def test_reject_unknown_grid_or_missing_conf(self):
        self.c=None
        with self.assertRaises(ValueError): self.save()
        self.c=np.ones_like(self.z)
        self.rgb=self.rgb[:,1:,:,:]
        with self.assertRaises(ValueError): self.save()

    def test_no_valid_view(self):
        self.c[0]=np.nan
        with self.assertRaises(ValueError): self.save()
        self.assertFalse(self.out.exists())

    def test_camera_intrinsics(self):
        self.K[0,0,0]=0
        with self.assertRaises(ValueError): self.save()

if __name__=='__main__': unittest.main()
