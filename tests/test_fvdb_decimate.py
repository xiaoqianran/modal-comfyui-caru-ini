import tempfile
import unittest
from pathlib import Path
import numpy as np
from fvdb_mesh.decimate import box_grid, fixture_mesh, fixture_paths, load_source_ply, proxy_gate

class MeshContract(unittest.TestCase):
    def test_cube_watertight(self):
        v,f=box_grid((0,0,0),(1,2,3),4)
        e=np.sort(f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1)
        self.assertTrue(np.all(np.unique(e,axis=0,return_counts=True)[1]==2))
        np.testing.assert_equal(v.max(0),[1,2,3])
        tris=v[f]; volume=np.einsum("ij,ij->i",tris[:,0],np.cross(tris[:,1],tris[:,2])).sum()/6
        self.assertAlmostEqual(volume,6)
    def test_fixture_is_metric_and_preserves_clearance_tests(self):
        v,f=fixture_mesh()
        np.testing.assert_allclose(v.min(0),[-3,-.12,-3],atol=1e-6)
        np.testing.assert_allclose(v.max(0),[3,2.4,3],atol=1e-6)
        tests=dict((name,expected) for name,_,expected in fixture_paths())
        self.assertEqual(tests,dict(wide_open=False,solid_wall=True,narrow_blocked=True))
    def test_ply_parser_and_reject_nontriangles(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"a.ply"
            header=b"ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar alpha\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n"
            v=np.zeros(3,dtype=[("v","<f4",(3,)),("rgba","u1",(4,))])
            v["v"]=[[0,0,0],[1,0,0],[0,1,0]]
            v["rgba"]=[10,20,30,255]
            face=np.zeros(1,dtype=[("count","u1"),("triangle","<i4",(3,))])
            face["count"]=3;face["triangle"]=[[0,1,2]]
            path.write_bytes(header+v.tobytes()+face.tobytes())
            p,t,c=load_source_ply(path)
            np.testing.assert_equal(p,v["v"]);np.testing.assert_equal(t,face["triangle"])
            np.testing.assert_equal(c,v["rgba"])
            face["count"]=4
            path.write_bytes(header+v.tobytes()+face.tobytes())
            with self.assertRaises(ValueError):load_source_ply(path)

    def test_collision_gate_never_claims_navigation(self):
        mesh={"degenerate_faces":0,"nonmanifold_edges":0}
        quality={"source_samples_within_2_voxels":1.,
                 "source_to_candidate":{"p95":0.},"candidate_to_source":{"p95":0.}}
        gate=proxy_gate(mesh,quality,True)
        self.assertTrue(gate["screen_passed"])
        self.assertFalse(gate["production_collision_ready"])
        mesh["nonmanifold_edges"]=5
        quality["source_samples_within_2_voxels"]=.64
        quality["source_to_candidate"]["p95"]=.064
        gate=proxy_gate(mesh,quality,False)
        self.assertFalse(gate["screen_passed"])
        self.assertEqual(len(gate["rejection_reasons"]),4)