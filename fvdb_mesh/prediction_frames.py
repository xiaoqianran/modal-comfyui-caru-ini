"""Adapt a completed official WorldMirror 3 or Delta3R frame export to fVDB direct TSDF."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .benchmark import checked_scene
from .prepare import digest


def convert(source, output, *, min_conf=None, masks=None):
    """masks/{frame:06d}.npy, when supplied, must be bool, True = retain."""
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    metadata = json.loads((source / "metadata.json").read_text(encoding="utf8"))
    model = metadata["model"]
    modes = {"worldmirror3": {"window", "single"}, "delta3r": {"kv", "vo"}}
    if (model not in modes or metadata["mode"] not in modes[model] or
            metadata["schema_version"] != 1 or "frames" not in metadata["formats"] or
            metadata["pose_convention"] != "OpenCV c2w" or
            metadata["depth"] != "camera Z, monocular scale" or
            metadata["image_size_order"] != "width,height"):
        raise ValueError("unsupported model, mode, or frame export conventions")
    if min_conf is not None and not np.isfinite(min_conf):
        raise ValueError("non-finite confidence threshold")
    n = metadata["frame_count"]
    if not isinstance(n, int) or not 2 <= n <= 64:
        raise ValueError("short-sequence adapter accepts 2..64 frames; longer captures need chunking")
    with np.load(source / "cameras.npz", allow_pickle=False) as cams:
        K, poses, sizes, ts, names = (cams[k] for k in
            ("intrinsics", "c2w", "image_size", "timestamps", "image_names"))
    if (K.shape != (n, 3, 3) or poses.shape != (n, 4, 4) or sizes.shape != (n, 2) or
            sizes.dtype.kind not in "iu" or not (sizes == sizes[0]).all() or sizes.min() < 1 or
            ts.shape != (n,) or not np.isfinite(ts).all() or
            (model == "delta3r" and not (np.diff(ts) > 0).all()) or
            names.shape != (n,) or names.dtype.kind != "U" or len(set(names.tolist())) != n):
        raise ValueError("camera/sequence metadata inconsistent; Delta3R requires time-ordered frames")
    if np.any(K[:, 0, 0] <= 0) or np.any(K[:, 1, 1] <= 0):
        raise ValueError("invalid focal length")
    w, h = map(int, sizes[0])
    if w*h*n > 64*1024*1024:
        raise ValueError("scene exceeds the bounded offline adapter pixel budget")
    predicted = {f"{i:06d}.npz" for i in range(n)}
    if {p.name for p in (source / "frames").glob("*.npz")} != predicted:
        raise ValueError("missing or unexpected numbered prediction frames")
    rgb = np.empty((n,h,w,3), np.uint8)
    depths = np.empty((n,h,w), np.float32)
    valid = np.empty((n,h,w), bool)
    for i in range(n):
        with np.load(source / "frames" / f"{i:06d}.npz", allow_pickle=False) as data:
            d, color, conf = (data[k] for k in ("depth", "image", "conf"))
        if (color.shape != (h,w,3) or color.dtype != np.uint8 or d.shape != (h,w) or
                conf.shape != (h,w) or d.dtype.kind != "f" or conf.dtype.kind != "f"):
            raise ValueError(f"unaligned or invalid depth, confidence or color in frame {i}")
        keep = np.isfinite(d) & (d > 0) & np.isfinite(conf)
        if min_conf is not None:
            keep &= conf >= min_conf
        if masks is not None:
            mask = np.load(Path(masks) / f"{i:06d}.npy", allow_pickle=False)
            if mask.shape != (h,w) or mask.dtype != bool:
                raise ValueError(f"invalid aligned mask in frame {i}")
            keep &= mask
        rgb[i], valid[i], depths[i] = color, keep, np.where(keep, d, 0)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "staged"
        stage.mkdir()
        bundle = stage / "scene.npz"
        np.savez_compressed(bundle, depth=depths, rgb=rgb, valid=valid,
                            c2w=poses.astype(np.float32), K=K.astype(np.float32))
        checked_scene(bundle)  # Same gate as the downstream TSDF; no GPU dependency.
        record = dict(model=model, mode=metadata["mode"], frame_count=n,
                      pose_convention=metadata["pose_convention"], depth=metadata["depth"],
                      metric_scale_known=False, min_confidence=min_conf,
                      masks="external aligned bool" if masks is not None else "not provided",
                      valid_pixels=valid.sum(axis=(1,2)).tolist(), image_names=names.tolist(),
                      timestamps=ts.tolist(), cameras_sha256=digest(source/"cameras.npz"),
                      scene_sha256=digest(bundle))
        (stage/"manifest.json").write_text(json.dumps(record, indent=2), encoding="utf8")
        stage.rename(output)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--min-conf", type=float)
    parser.add_argument("--masks", type=Path)
    print(json.dumps(convert(**vars(parser.parse_args())), indent=2))

