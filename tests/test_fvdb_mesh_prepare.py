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

class OrbitAlignedPrepareTest(unittest.TestCase):
    def test_16_views_rectangular_resize_and_strict_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); scene=root/"wm"; images=root/"views"
            (scene/"depth").mkdir(parents=True); images.mkdir()
            K=[[350,0,259],[0,350,175],[0,0,1]]
            poses=[]
            rows=[]
            for i in range(16):
                pose=np.eye(4); pose[0,3]=i*.04
                poses.append(dict(camera_id=i,matrix=pose.tolist()))
                ip=images/f"view_{i:02}.png"
                Image.new("RGB",(768,512),(i,30,80)).save(ip)
                rows.append(dict(file=ip.name,index=i*4,sha256=hashlib.sha256(ip.read_bytes()).hexdigest()))
                np.save(scene/"depth"/f"depth_{i:04}.npy",np.full((350,518),2.,np.float32))
            (scene/"camera_params.json").write_text(json.dumps(dict(num_cameras=16,extrinsics=poses,
                intrinsics=[dict(camera_id=i,matrix=K) for i in range(16)])),encoding="utf8")
            (scene/"sky_mask").mkdir()
            for i in range(16):
                mask=np.zeros((350,518),np.uint8);mask[0,:]=255
                Image.fromarray(mask).save(scene/"sky_mask"/f"sky_mask_{i:04}.png")
            manifest={str(f.relative_to(scene).as_posix()):[f.stat().st_size,hashlib.sha256(f.read_bytes()).hexdigest()]
                      for f in scene.rglob("*") if f.is_file()}
            mp=scene/"manifest.json"; mp.write_text(json.dumps(manifest),encoding="utf8")
            rp=root/"receipt.json"; rp.write_text(json.dumps({"frames":rows}),encoding="utf8")
            dest=root/"aligned"
            report=prepare(scene,images,mp,dest,image_receipt=rp,copy_splats=False,use_sky_mask=True)
            self.assertEqual(report["image_size"],[518,350])
            self.assertFalse((dest/"gaussians.ply").exists())
            with np.load(dest/"scene.npz",allow_pickle=False) as a:
                self.assertEqual(a["rgb"].shape,(16,350,518,3))
                self.assertTrue(np.allclose(a["K"][0],K))
                self.assertTrue(np.all(a["rgb"][3]==[3,30,80]))
                self.assertFalse(a["valid"][:,0,:].any())
                self.assertTrue(a["valid"][:,1:,:].all())
                self.assertTrue(np.allclose(a["c2w"][-1,0,3],.6))
            rows[1]["sha256"]="f"*64
            rp.write_text(json.dumps({"frames":rows}),encoding="utf8")
            with self.assertRaisesRegex(ValueError,"SHA mismatch"):
                prepare(scene,images,mp,root/"bad",image_receipt=rp,copy_splats=False)
            self.assertFalse((root/"bad").exists())
            rows[1]["index"]=rows[0]["index"]
            rp.write_text(json.dumps({"frames":rows}),encoding="utf8")
            with self.assertRaisesRegex(ValueError,"count/order"):
                prepare(scene,images,mp,root/"wrong-order",image_receipt=rp,copy_splats=False)


if __name__=="__main__": unittest.main()
