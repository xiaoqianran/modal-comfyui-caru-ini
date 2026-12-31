import hashlib
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from fvdb_mesh.prepare import prepare

class PrepareTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.root=Path(cls.tmp.name)
        cls.result=cls.root/"output"/"scene"
        cls.img=cls.root/"images"
        (cls.result/"depth").mkdir(parents=True)
        cls.img.mkdir()
        i=np.eye(4).tolist()
        k=[[300,0,252],[0,300,252],[0,0,1]]
        cameras={"num_cameras":32,"extrinsics":[{"camera_id":j,"matrix":i} for j in range(32)],
                 "intrinsics":[{"camera_id":j,"matrix":k} for j in range(32)]}
        (cls.result/"camera_params.json").write_text(json.dumps(cameras),encoding="utf-8")
        (cls.result/"gaussians.ply").write_bytes(b"fixture")
        for j in range(32):
            np.save(cls.result/"depth"/f"depth_{j:04}.npy",np.ones((504,504),dtype=np.float32))
            Image.new("RGB",(512,512),(40,60,80)).save(cls.img/f"frame_{j:04}.png")
        source=cls.root/"output"
        files={}
        for f in cls.result.rglob("*"):
            if f.is_file():
                files[f.relative_to(source).as_posix()]=[f.stat().st_size,hashlib.sha256(f.read_bytes()).hexdigest()]
        cls.manifest=source/"manifest.json"
        cls.manifest.write_text(json.dumps(files),encoding="utf-8")
    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()
    def test_valid_and_refuse_overwrite(self):
        dest=self.root/"staged"
        r=prepare(self.result,self.img,self.manifest,dest)
        with np.load(dest/"scene.npz") as a:
            self.assertEqual(a["depth"].shape,(32,504,504))
            self.assertEqual(a["rgb"].shape,(32,504,504,3))
            self.assertEqual(a["valid"].shape,(32,504,504))
            self.assertTrue(a["valid"].all())
            self.assertEqual(a["c2w"].shape,(32,4,4))
            self.assertEqual(a["K"].shape,(32,3,3))
        self.assertIn("not metrically calibrated",r["scale"])
        with self.assertRaises(FileExistsError): prepare(self.result,self.img,self.manifest,dest)
    def test_reject_bad_manifest(self):
        data=json.loads(self.manifest.read_text(encoding="utf-8"))
        path=next(x for x in data if x.endswith("camera_params.json"))
        data[path][1]="0"*64
        bad=self.manifest.parent/"bad-manifest.json"
        bad.write_text(json.dumps(data),encoding="utf-8")
        with self.assertRaises(ValueError): prepare(self.result,self.img,bad,self.root/"bad")
        self.assertFalse((self.root/"bad").exists())

if __name__=="__main__": unittest.main()
