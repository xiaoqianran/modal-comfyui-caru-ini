"""Validate and stage WorldMirror 2 images, depth, cameras, and Gaussian splats."""
from __future__ import annotations
import argparse, hashlib, json, shutil
from pathlib import Path
import numpy as np
from PIL import Image

def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()

def prepare(result_root: Path, images_root: Path, manifest_path: Path, output: Path) -> dict:
    result_root, images_root, manifest_path, output = map(Path, (result_root, images_root, manifest_path, output))
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    source_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_root = manifest_path.parent.resolve()
    def verify(path: Path) -> None:
        key = path.resolve().relative_to(source_root).as_posix()
        record = source_manifest.get(key)
        if not record or record[0] != path.stat().st_size or record[1] != digest(path):
            raise ValueError(f"Input does not match source manifest: {path.name}")
    cameras_path = result_root / "camera_params.json"
    splats_path = result_root / "gaussians.ply"
    verify(cameras_path)
    verify(splats_path)
    cameras = json.loads(cameras_path.read_text(encoding="utf-8"))
    n = cameras["num_cameras"]
    if n != 32:
        raise ValueError(f"Expected 32 views; found {n}")
    def matrices(key, shape):
        items = cameras[key]
        if sorted(int(x["camera_id"]) for x in items) != list(range(n)):
            raise ValueError(f"Invalid {key} camera IDs")
        arr = np.stack([np.asarray(x["matrix"], dtype=np.float32) for x in sorted(items, key=lambda x:x["camera_id"])])
        if arr.shape != (n, *shape) or not np.isfinite(arr).all():
            raise ValueError(f"Invalid {key} shape/values")
        return arr
    c2w = matrices("extrinsics", (4,4))
    k = matrices("intrinsics", (3,3))
    if not np.allclose(c2w[:,3,:], [0,0,0,1], atol=1e-5):
        raise ValueError("Invalid camera homogeneous transform")
    rot = c2w[:,:3,:3]
    if not np.allclose(rot @ rot.transpose(0,2,1), np.eye(3), atol=1e-3) or np.any(np.linalg.det(rot) <= 0):
        raise ValueError("Invalid camera rotations")
    if np.any(k[:,0,0] <= 0) or np.any(k[:,1,1] <= 0):
        raise ValueError("Invalid focal length")
    depth, rgb, valid, inputs = [], [], [], []
    for i in range(n):
        dp = result_root / "depth" / f"depth_{i:04}.npy"
        ip = images_root / f"frame_{i:04}.png"
        verify(dp)
        if not ip.is_file():
            raise FileNotFoundError(ip)
        d = np.load(dp, allow_pickle=False)
        if d.shape != (504,504) or d.dtype != np.float32:
            raise ValueError(f"Unexpected depth shape or type for view {i}")
        with Image.open(ip) as original:
            if original.size != (512,512):
                raise ValueError(f"Unexpected input image size for view {i}")
            # Match WorldMirror's alpha composite and BICUBIC resize.
            image = original.convert("RGBA")
            alpha = image.getchannel("A").resize((504,504), Image.Resampling.BICUBIC)
            white = Image.new("RGBA", image.size, "white")
            image = Image.alpha_composite(white, image).convert("RGB").resize((504,504), Image.Resampling.BICUBIC)
            color = np.asarray(image, dtype=np.uint8)
            mask = (np.asarray(alpha) > 0) & np.isfinite(d) & (d > 0)
        if not mask.any():
            raise ValueError(f"No valid depth in view {i}")
        depth.append(d)
        rgb.append(color)
        valid.append(mask)
        inputs.append({"image":ip.name,"image_sha256":digest(ip),"depth":dp.name,"depth_sha256":digest(dp),"valid_pixels":int(mask.sum())})
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output/"scene.npz", depth=np.stack(depth), rgb=np.stack(rgb), valid=np.stack(valid), c2w=c2w, K=k)
    shutil.copyfile(splats_path, output/"gaussians.ply")
    if digest(output/"gaussians.ply") != digest(splats_path):
        raise IOError("Splat copy hash mismatch")
    record = {"source":"WorldMirror 2 Building", "source_camera_sha256":digest(cameras_path),
              "source_manifest_sha256":digest(manifest_path), "views":n, "image_size":[504,504],
              "c2w":"OpenCV camera-to-world", "scale":"model relative; not metrically calibrated",
              "mask":"alpha > 0 and finite positive depth; model sky masks not preserved, not equivalent to foreground",
              "resize":"PIL BICUBIC 512x512 to 504x504 (WorldMirror 2 preprocessing)", "inputs":inputs,
              "files":{name:{"bytes":(output/name).stat().st_size,"sha256":digest(output/name)} for name in ("scene.npz","gaussians.ply")}}
    (output/"manifest.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    return record

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--result-root",required=True,type=Path)
    p.add_argument("--images-root",required=True,type=Path)
    p.add_argument("--manifest",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    print(json.dumps(prepare(args.result_root,args.images_root,args.manifest,args.output),indent=2))
