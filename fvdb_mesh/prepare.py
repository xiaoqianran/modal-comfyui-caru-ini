"""Validate and stage aligned WorldMirror 2 images, depth, cameras and optional Gaussian splats."""
from __future__ import annotations
import argparse, hashlib, json, shutil
from pathlib import Path
import numpy as np
from PIL import Image


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _aligned_images(images_root: Path, n: int, receipt: Path | None):
    # WorldMirror directory inference sorts the actual image filenames lexically.
    actual = sorted(p.name for p in images_root.iterdir()
                    if p.is_file() and p.suffix in {".jpg", ".jpeg", ".png", ".webp"})
    if receipt is None:
        names = [f"frame_{i:04}.png" for i in range(n)]
        expected = [None]*n
    else:
        rows = json.loads(receipt.read_text(encoding="utf-8"))["frames"]
        names = [x["file"] for x in rows]
        expected = [x["sha256"] for x in rows]
        indices = [x["index"] for x in rows]
        if (len(rows) != n or not all(type(i) is int for i in indices)
                or indices != sorted(set(indices))):
            raise ValueError("Image receipt count/order does not match cameras")
        if not all(Path(name).name == name and name.endswith(".png") for name in names):
            raise ValueError("Invalid frame path in image receipt")
    if names != actual:
        raise ValueError("Image set or lexical order does not match WorldMirror input")
    return [(images_root/name, sha) for name, sha in zip(names, expected)]


def _preprocess_shape(size, target):
    # Match the pinned WM2 inference_utils: adaptive longest edge,
    # 14-pixel patch rounding, then center-crop if either edge exceeds target.
    if type(target) is not int or not 28 <= target <= 2048:
        raise ValueError("Unsupported WorldMirror target size")
    w,h = size
    effective = max(min(max(w,h),target)//14*14,28)
    if w >= h:
        nw,nh = effective,round(h*(effective/w)/14)*14
    else:
        nw,nh = round(w*(effective/h)/14)*14,effective
    if min(nw,nh) < 14:
        raise ValueError("Image aspect ratio is too extreme")
    left,top = max((nw-effective)//2,0),max((nh-effective)//2,0)
    return (nw,nh),(left,top,left+min(nw,effective),top+min(nh,effective))


def prepare(result_root: Path, images_root: Path, manifest_path: Path, output: Path,
            *, image_receipt: Path | None = None, target_size: int = 518,
            copy_splats: bool = True, use_sky_mask: bool = False) -> dict:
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
    if copy_splats:
        verify(splats_path)
    cameras = json.loads(cameras_path.read_text(encoding="utf-8"))
    n = cameras["num_cameras"]
    if type(n) is not int or not 16 <= n <= 32:
        raise ValueError(f"Expected 16..32 views; found {n}")
    aligned = _aligned_images(images_root,n,Path(image_receipt) if image_receipt else None)
    expected_depth = [f"depth_{i:04}.npy" for i in range(n)]
    if sorted(p.name for p in (result_root/"depth").glob("*.npy")) != expected_depth:
        raise ValueError("Depth files do not align one-to-one with camera IDs")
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
    if np.any(k[:,0,0] <= 0) or np.any(k[:,1,1] <= 0) or not np.allclose(k[:,2,:], [0,0,1], atol=1e-5):
        raise ValueError("Invalid intrinsic matrix")
    if use_sky_mask:
        names = [f"sky_mask_{i:04}.png" for i in range(n)]
        if sorted(p.name for p in (result_root/"sky_mask").glob("*.png")) != names:
            raise ValueError("Sky-mask files do not align one-to-one with camera IDs")
    depth, rgb, valid, inputs = [], [], [], []
    original_size, processed_size = None, None
    for i,(ip, expected_sha) in enumerate(aligned):
        dp = result_root / "depth" / expected_depth[i]
        verify(dp)
        image_sha = digest(ip)
        if expected_sha is not None and image_sha != expected_sha:
            raise ValueError(f"Image receipt SHA mismatch: {ip.name}")
        d = np.load(dp, allow_pickle=False)
        with Image.open(ip) as original:
            if original.mode not in ("RGB","RGBA"):
                raise ValueError(f"Unexpected image mode: {ip.name}")
            if original_size is None:
                original_size=original.size
                resize,crop=_preprocess_shape(original_size,target_size)
                processed_size=(crop[2]-crop[0],crop[3]-crop[1])
            if original.size != original_size:
                raise ValueError("All input RGB dimensions must match")
            if d.shape != tuple(processed_size[::-1]) or d.dtype != np.float32:
                raise ValueError(f"Unexpected depth shape or type for view {i}: {d.shape}; expected {processed_size[::-1]}")
            image = original.convert("RGBA")
            alpha = image.getchannel("A").resize(resize, Image.Resampling.BICUBIC).crop(crop)
            white = Image.new("RGBA", image.size, "white")
            image = Image.alpha_composite(white, image).convert("RGB").resize(resize, Image.Resampling.BICUBIC).crop(crop)
            color = np.asarray(image, dtype=np.uint8)
            mask = (np.asarray(alpha) > 0) & np.isfinite(d) & (d > 0)
        if use_sky_mask:
            mp=result_root/"sky_mask"/names[i]
            verify(mp)
            with Image.open(mp) as sky:
                if sky.mode!="L" or sky.size!=processed_size:
                    raise ValueError("Sky mask is not aligned with depth")
                sky_pixels=np.asarray(sky)
            if not np.isin(sky_pixels,[0,255]).all():
                raise ValueError("Expected binary upstream sky visualization")
            # WM2 exports bitwise NOT of its internal non-sky mask: white=sky.
            mask &= sky_pixels==0
        if not mask.any():
            raise ValueError(f"No valid depth in view {i}")
        depth.append(d)
        rgb.append(color)
        valid.append(mask)
        inputs.append({"image":ip.name,"image_sha256":image_sha,"depth":dp.name,"depth_sha256":digest(dp),"valid_pixels":int(mask.sum())})
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output/"scene.npz", depth=np.stack(depth), rgb=np.stack(rgb), valid=np.stack(valid), c2w=c2w, K=k)
    names=["scene.npz"]
    if copy_splats:
        shutil.copyfile(splats_path, output/"gaussians.ply")
        if digest(output/"gaussians.ply") != digest(splats_path):
            raise IOError("Splat copy hash mismatch")
        names.append("gaussians.ply")
    record = {"source":"WorldMirror 2 aligned RGB and raw Z depth", "source_camera_sha256":digest(cameras_path),
              "source_manifest_sha256":digest(manifest_path), "views":n, "image_size":list(processed_size),
              "input_image_size":list(original_size), "target_size":target_size,
              "c2w":"OpenCV camera-to-world", "intrinsics":"already on processed depth grid; no rescaling",
              "scale":"model relative; not metrically calibrated",
              "mask":"alpha > 0 and finite positive depth" + (" and WM2 predicted non-sky" if use_sky_mask else "; sky not masked"),
              "resize":"PIL BICUBIC + WM2 adaptive 14px resize/center-crop", "inputs":inputs,
              "files":{name:{"bytes":(output/name).stat().st_size,"sha256":digest(output/name)} for name in names}}
    (output/"manifest.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    return record


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--result-root",required=True,type=Path)
    p.add_argument("--images-root",required=True,type=Path)
    p.add_argument("--manifest",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--image-receipt",type=Path)
    p.add_argument("--target-size",type=int,default=518)
    p.add_argument("--direct-only",action="store_true")
    p.add_argument("--use-sky-mask",action="store_true")
    args=p.parse_args()
    print(json.dumps(prepare(args.result_root,args.images_root,args.manifest,args.output,
        image_receipt=args.image_receipt,target_size=args.target_size,copy_splats=not args.direct_only,
        use_sky_mask=args.use_sky_mask),indent=2))
