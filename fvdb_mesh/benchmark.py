"""A/B two sources of depth with the same cameras, sparse grid and surface estimator."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def grid_scale(depth, valid, K):
    """One projected source pixel at median valid scene depth; no assumed metric scale."""
    z = depth[valid & np.isfinite(depth) & (depth > 0)]
    if z.size == 0:
        raise ValueError("no finite positive depth")
    focal = np.asarray(K)[:, [0, 1], [0, 1]]
    if not np.isfinite(focal).all() or focal.min() <= 0:
        raise ValueError("invalid focal length")
    voxel = float(np.median(z) / np.median(focal))
    return voxel, 3.0 * voxel


def checked_scene(p):
    with np.load(p, allow_pickle=False) as src:
        a = {k: src[k] for k in ("depth", "rgb", "valid", "c2w", "K")}
    z, col, valid, pose, intr = (a[k] for k in ("depth", "rgb", "valid", "c2w", "K"))
    if z.ndim != 3 or not len(z) or valid.shape != z.shape or col.shape != (*z.shape, 3):
        raise ValueError("depth, color and validity must share a calibrated pixel grid")
    if pose.shape != (len(z), 4, 4) or intr.shape != (len(z), 3, 3):
        raise ValueError("camera count/shape mismatch")
    if col.dtype != np.uint8 or valid.dtype != bool or not np.isfinite(pose).all() or not np.isfinite(intr).all():
        raise ValueError("invalid scene data")
    if not np.allclose(pose[:, 3], [0, 0, 0, 1], atol=2e-4) or not np.allclose(intr[:, 2], [0, 0, 1], atol=1e-4):
        raise ValueError("not OpenCV pinhole camera-to-world matrices")
    r = pose[:, :3, :3]
    if not np.allclose(np.linalg.det(r), 1.0, atol=.003) or not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=.003):
        raise ValueError("non-rigid transform")
    valid &= np.isfinite(z) & (z > 0)
    if not valid.reshape(len(z), -1).any(1).all():
        raise ValueError("view with zero valid depths")
    a["depth"] = np.where(valid, z, 0).astype(np.float32)
    return a


def direct_tsdf(data, voxel, margin):
    import torch
    from fvdb import Grid
    t = torch.float16
    g = Grid.from_zero_voxels(voxel_size=voxel, origin=0., device="cuda")
    tsdf = torch.empty(0, device="cuda", dtype=t)
    weights = torch.empty_like(tsdf)
    colors = torch.empty((0, 3), device="cuda", dtype=torch.uint8)
    for i in range(len(data["depth"])):
        g, tsdf, weights, colors = g.integrate_tsdf_with_features(
            margin, data["K"][i:i+1].to(t), data["c2w"][i:i+1].to(t),
            tsdf, colors, weights, data["depth"][i:i+1].to(t),
            data["rgb"][i:i+1], data["valid"][i:i+1].to(t))
        # Keep allocator policy comparable to upstream's fusion loop.
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    keep = g.pruned_grid(weights > 0)
    return keep, keep.inject_from(g, tsdf), keep.inject_from(g, colors)


def colored_mesh(grid, tsdf, features):
    v, f, _ = grid.marching_cubes(tsdf, 0.0)
    c = grid.sample_trilinear(v, features.to(tsdf.dtype)).clamp(0, 255).round().to(features.dtype)
    return v, f, c


def qa_mesh(v, f, color, s, out):
    import cv2
    if not (len(v) and len(f) and np.isfinite(v).all() and f.min() >= 0 and f.max() < len(v)):
        raise ValueError("invalid mesh")
    # Same-camera vertex z-buffer, not an independent/ground-truth surface score.
    pix_cov, err, previews = [], [], []
    h, w = s["depth"].shape[1:]
    step = 2  # QA thumbnails only. Both actual mesh exports use full pixel resolution.
    sh, sw = (h+step-1)//step, (w+step-1)//step
    for i in np.unique(np.linspace(0, len(s["depth"])-1, 4, dtype=int)):
        inv = np.linalg.inv(s["c2w"][i])
        cam = v @ inv[:3, :3].T + inv[:3, 3]
        z = cam[:, 2]
        pos = np.flatnonzero(z > 1e-5)
        uvw = cam[pos] @ s["K"][i].T
        xy = np.rint(uvw[:, :2] / uvw[:, 2:] / step).astype(np.int64)
        x, y = xy.T
        sel = (x >= 0) & (y >= 0) & (x < sw) & (y < sh)
        idx, px = pos[sel], (y[sel]*sw+x[sel])
        # Stable frontmost sample per QA pixel.
        order = np.argsort(z[idx], kind="stable")
        ids, first = np.unique(px[order], return_index=True)
        nearest = idx[order[first]]
        ref = s["depth"][i, ::step, ::step].reshape(-1)
        mask = s["valid"][i, ::step, ::step].reshape(-1)
        pix_cov.append(float(mask[ids].sum()/max(1, mask.sum())))
        ok = mask[ids]
        if ok.any():
            err.append(float(np.median(np.abs(z[nearest[ok]]-ref[ids[ok]])/ref[ids[ok]])))
        canvas = np.full((sh*sw, 3), 32, dtype=np.uint8)
        canvas[ids] = color[nearest]
        previews.append(np.vstack((s["rgb"][i, ::step, ::step], canvas.reshape(sh, sw, 3))))
    if not cv2.imwrite(str(out.with_suffix(".jpg")), np.concatenate(previews, axis=1)[:, :, ::-1]):
        raise RuntimeError("could not save visual QC")
    return {"vertices": len(v), "faces": len(f), "bounds": [v.min(0).tolist(), v.max(0).tolist()],
            "finite": True, "view_sample_pixel_coverage": pix_cov, "median_relative_z_error_by_view": err,
            "quality_metric": "visible vertex z-buffer against input WM2 depth on 4 included views; not ground truth"}


def decode_opacity(field, encoding, xp):
    """Convert only explicitly identified WorldMirror probability fields. Never infer the schema from range."""
    if encoding == "standard-logit":
        return field
    if encoding != "worldmirror-linear":
        raise ValueError("unknown opacity encoding")
    if not xp.isfinite(field).all() or not ((field >= 0) & (field <= 1)).all():
        raise ValueError("not valid WorldMirror linear opacity")
    p = xp.clip(field, 1e-6, 1.-1e-6)
    return xp.log(p) - xp.log1p(-p)


def benchmark(folder: Path, opacity_encoding: str):
    import torch
    import trimesh
    import fvdb_reality_capture as frc
    from importlib import metadata
    clock = time.perf_counter
    sync = torch.cuda.synchronize
    def timed(fn):
        sync(); t = clock(); value = fn(); sync()
        return value, round(clock()-t, 5)
    if torch.cuda.get_device_capability() != (12, 0):
        raise ValueError("expected PRO 6000 Blackwell SM120")
    out = folder / "out"
    out.mkdir(parents=True, exist_ok=True)
    whole = clock()
    scene, read = timed(lambda: checked_scene(folder / "scene.npz"))
    voxel, margin = grid_scale(scene["depth"], scene["valid"], scene["K"])
    far = min(float(scene["depth"].max()) * 1.25, float(np.finfo(np.float16).max))
    if far < scene["depth"].max(): raise ValueError("scene exceeds fp16 depth range; rescale first")
    data, upload = timed(lambda: {k: torch.from_numpy(np.ascontiguousarray(v)).cuda() for k,v in scene.items()})
    (model, _), load = timed(lambda: frc.GaussianSplat3d.from_ply(folder / "gaussians.ply", device="cuda"))
    def adapt():
        model.logit_opacities = decode_opacity(model.logit_opacities, opacity_encoding, torch)
    _, opacity_s = timed(adapt)
    sizes = torch.tensor([scene["depth"].shape[1:]] * len(scene["depth"]), dtype=torch.int32)
    result = {"gpu": torch.cuda.get_device_name(), "compute_capability": list(torch.cuda.get_device_capability()),
              "versions": {k: metadata.version(k) for k in ["fvdb-core", "fvdb-reality-capture", "torch"]},
              "views": len(sizes), "hw": sizes[0].tolist(), "voxel_scene_units": voxel, "truncation_scene_units": margin,
              "input_read_s": read, "input_h2d_s": upload, "gaussians_load_s": load, "opacity_encoding": opacity_encoding, "opacity_adapter_s": opacity_s, "runs": [], "quality": {},
              "artifacts": {}, "metric_scale_known": False, "near_scene_units": 0., "far_scene_units": far, "gaussians": int(model.num_gaussians)}
    class TimedRenderer:
        """Measure delegated upstream rasterization without an extra GPU synchronization per view."""
        def __init__(self, wrapped):
            self.wrapped, self.events = wrapped, []
        def __getattr__(self, name):
            return getattr(self.wrapped, name)
        def render_images_and_depths(self, *args, **kwargs):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            result = self.wrapped.render_images_and_depths(*args, **kwargs)
            end.record()
            self.events.append((start, end))
            return result
    renderer = TimedRenderer(model)
    def splat():
        renderer.events.clear()
        return frc.tools.tsdf_from_splats(renderer, data["c2w"], data["K"], sizes, truncation_margin=margin,
                                          grid_shell_thickness=3., near=0., far=far, alpha_threshold=.1,
                                          dtype=torch.float16, feature_dtype=torch.uint8, show_progress=False)
    with torch.inference_mode():
        for index, route in enumerate(("direct", "splat", "splat", "direct")):
            torch.cuda.reset_peak_memory_stats()
            (grid, tsdf, feat), t1 = timed(lambda: direct_tsdf(data,voxel,margin) if route=="direct" else splat())
            meshes, t2 = timed(lambda: colored_mesh(grid, tsdf, feat))
            verts, faces = int(meshes[0].size(0)), int(meshes[1].size(0))
            record = {"round": index+1, "route":route, "fusion_including_render_if_splat_s": t1,
                      "surface_and_vertex_rgb_s": t2, "geometry_s": round(t1+t2,5),
                      "peak_allocated_gib": round(torch.cuda.max_memory_allocated()/2**30,3),
                      "peak_reserved_gib": round(torch.cuda.max_memory_reserved()/2**30,3),
                      "voxels": int(grid.num_voxels), "vertices": verts, "faces": faces}
            if route == "splat":
                render_s = sum(a.elapsed_time(b) for a,b in renderer.events) / 1000.
                record["splat_raster_cuda_s"] = round(render_s,5)
                record["fusion_other_wall_s"] = round(t1-render_s,5)
            if index >= 2:
                arrays, record["d2h_s"] = timed(lambda: tuple(x.detach().cpu().numpy() for x in meshes))
                v,f,c = arrays
                path = out / (route + ".ply")
                t = clock()
                trimesh.Trimesh(vertices=v, faces=f, vertex_colors=c, process=False).export(path)
                record["encode_write_s"] = round(clock()-t,5)
                t = clock()
                result["quality"][route] = qa_mesh(v, f, c, scene, path)
                record["qa_s"] = round(clock()-t,5)
                for path2 in (path,path.with_suffix(".jpg")):
                    with path2.open("rb") as file:
                        result["artifacts"][path2.name] = hashlib.file_digest(file,"sha256").hexdigest()
            result["runs"].append(record)
            print(json.dumps(record), flush=True)
            del meshes, grid, tsdf, feat
            torch.cuda.empty_cache()
    result["worker_wall_s"] = round(clock()-whole,5)
    return result
