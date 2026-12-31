"""Private VGGT / DA3 native depth -> the shared fVDB TSDF path (no camera priors)."""
import argparse
import gc
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .benchmark import checked_scene
from .prepare import digest

from .native_specs import MODELS

def bundle(z, conf, rgb, w2c, K, out, *, sky=None, min_conf=None):
    """On the model's own pixel grid. All arrays are batched by view, not scene."""
    z, conf, rgb, w2c, K = map(np.asarray, (z, conf, rgb, w2c, K))
    if (z.ndim != 3 or not 2 <= len(z) <= 64 or z.size > 64*1024**2 or
        z.dtype.kind != "f" or conf.dtype.kind != "f" or conf.shape != z.shape or
        rgb.shape != (*z.shape, 3) or rgb.dtype != np.uint8):
        raise ValueError("invalid confidence, depth, or native RGB grid")
    n = len(z)
    if w2c.shape == (n, 3, 4):
        bottom = np.broadcast_to([0, 0, 0, 1], (n, 1, 4))
        w2c = np.concatenate([w2c, bottom], axis=1)
    if (w2c.shape != (n, 4, 4) or K.shape != (n, 3, 3) or not np.isfinite(w2c).all() or
        not np.isfinite(K).all() or (K[:,(0,1),(0,1)] <= 0).any()):
        raise ValueError("invalid predicted camera matrices")
    valid = (z > 0) & np.isfinite(z) & np.isfinite(conf)
    if min_conf is not None:
        if not np.isfinite(min_conf):
            raise ValueError("invalid min_conf")
        valid &= conf >= min_conf
    if sky is not None:
        if sky.dtype != bool or sky.shape != z.shape:
            raise ValueError("invalid native sky mask")
        valid &= ~sky
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=out.parent) as t:
        tmp = Path(t)/"scene.npz"
        np.savez_compressed(tmp, depth=np.where(valid,z,0).astype(np.float32), rgb=rgb, valid=valid,
                            K=K.astype(np.float32), c2w=np.linalg.inv(w2c.astype(np.float64)).astype(np.float32))
        checked_scene(tmp)  # downstream requires finite rigid, per-view nonempty geometry
        tmp.rename(out)
    return list(z.shape)

def load(model, weights):
    # A CPU stage must verify the full digest before GPU allocation.
    weights = Path(weights)
    if not (weights/"config.json").is_file() or (weights/"model.safetensors").stat().st_size != MODELS[model][2]:
        raise ValueError("wrong local checkpoint")
    if model == "vggt":
        from vggt.models.vggt import VGGT as Engine
    else:
        from depth_anything_3.api import DepthAnything3 as Engine
    return Engine.from_pretrained(str(weights), local_files_only=True).eval().cuda()

def predict(model, engine, files):
    import torch
    with torch.inference_mode():
        if model == "vggt":
            from vggt.utils.load_fn import load_and_preprocess_images
            from vggt.utils.pose_enc import pose_encoding_to_extri_intri
            images = load_and_preprocess_images(list(map(str, files))).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = engine(images)
            E, K = pose_encoding_to_extri_intri(p["pose_enc"].float(), images.shape[-2:])
            def host(t):
                return t.detach().float().cpu().numpy()
            color = images.permute(0,2,3,1).mul(255).round().clamp(0,255).byte().cpu().numpy()
            return (host(p["depth"][0,...,0]), host(p["depth_conf"][0]), color, host(E[0]), host(K[0])), None
        p = engine.inference(image=list(map(str,files)), infer_gs=False,
                             process_res=518, process_res_method="upper_bound_resize")
        if p.is_metric:
            raise ValueError("unexpected metric model; this baseline is relative-scale")
        return (p.depth,p.conf,p.processed_images,p.extrinsics,p.intrinsics),p.sky

def run(model, weights, images, output, truth=None):
    import torch
    import trimesh
    from PIL import Image
    from .analytic_room import depth_error
    from .direct import fuse
    files = sorted(Path(images).glob("*.png"))
    if not 2 <= len(files) <= 64:
        raise ValueError("expected 2..64 ordered PNGs")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    scene = output/"scene.npz"
    clock=time.monotonic
    torch.cuda.reset_peak_memory_stats()
    start=clock(); engine=load(model,weights); torch.cuda.synchronize(); loaded=clock()
    args,sky=predict(model,engine,files); torch.cuda.synchronize(); predicted=clock()
    peak=torch.cuda.max_memory_allocated()/2**30
    del engine
    gc.collect(); torch.cuda.empty_cache()
    shape=bundle(*args,scene,sky=sky)
    del args,sky
    info=dict(model=model,repository=MODELS[model][0],revision=MODELS[model][1],
              gpu=torch.cuda.get_device_name(),metric_scale_known=False,pose_prior=False,
              input_sha256=[digest(f) for f in files], native_shape=shape, load_s=loaded-start,
              predict_s=predicted-loaded,inference_peak_allocated_GiB=peak)
    if truth is not None:
        # Only for the square generated room. Both official paths perform a whole-image resize;
        # align predictions to original pixel centers, never treat this as a native 512 result.
        g=np.load(truth,allow_pickle=False)
        if g.shape != (len(files),512,512) or shape != [len(files),518,518]:
            raise ValueError("unsupported fixture alignment")
        for f in files:
            with Image.open(f) as im:
                if im.size != (512,512): raise ValueError("not a square room fixture")
        idx=np.floor((np.arange(512)+.5)*518/512).astype(int)
        s=checked_scene(scene)
        sampled={k:s[k][:,idx[:,None],idx[None,:]] for k in ("depth","valid")}
        info["quality"]=depth_error(sampled,g)
        info["alignment"]="nearest centers on original square 512 grid; scale fitted on first frame"
    torch.cuda.reset_peak_memory_stats(); t=clock()
    ply=output/"mesh.ply"; info["geometry"]=fuse(scene,ply)
    torch.cuda.synchronize(); info["fusion_s"]=clock()-t
    glb=output/"mesh.glb"
    mesh=trimesh.load(ply,force="mesh",process=False)
    mesh.export(glb)
    check=trimesh.load(glb,force="mesh",process=False)
    if not len(check.faces) or len(check.faces)!=info["geometry"]["faces"]:
        raise ValueError("GLB triangle export mismatch")
    info.update(glb_sha256=digest(glb), total_s=clock()-start)
    (output/"report.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    return info

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=MODELS); p.add_argument("weights",type=Path)
    p.add_argument("images",type=Path); p.add_argument("output",type=Path); p.add_argument("--truth",type=Path)
    print(json.dumps(run(**vars(p.parse_args())),indent=2))
