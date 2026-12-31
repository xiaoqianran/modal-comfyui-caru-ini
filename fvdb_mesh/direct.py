"""Direct fVDB TSDF path only; neither a Gaussian PLY nor a renderer is required."""
import argparse
from pathlib import Path

import numpy as np

from .benchmark import checked_scene, colored_mesh, direct_tsdf, grid_scale


def fuse(scene_path, output):
    import torch
    import trimesh

    scene = checked_scene(scene_path)
    voxel, margin = grid_scale(scene["depth"], scene["valid"], scene["K"])
    for field in ("depth", "K", "c2w"):
        if np.abs(scene[field]).max() > np.finfo(np.float16).max:
            raise ValueError(f"{field} outside fVDB FP16 range; rescale coherently first")
    with torch.inference_mode():
        data = {k: torch.from_numpy(np.ascontiguousarray(v)).cuda() for k, v in scene.items()}
        verts, faces, colors = colored_mesh(*direct_tsdf(data, voxel, margin))
        v, f, c = (x.detach().cpu().numpy() for x in (verts, faces, colors))
    if not (len(v) and len(f) and np.isfinite(v).all() and f.min() >= 0 and f.max() < len(v)):
        raise ValueError("TSDF produced an invalid or empty surface")
    payload = trimesh.Trimesh(vertices=v, faces=f, vertex_colors=c, process=False).export(file_type="ply")
    with Path(output).open("xb") as file:
        file.write(payload)
    return {"vertices":len(v), "faces":len(f), "voxel_scene_units":voxel, "metric_scale_known":False}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    print(fuse(a.scene, a.output))

