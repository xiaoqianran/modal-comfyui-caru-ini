"""H3 Orbit -> WorldMirror2 offline handoff. No network, Modal calls, or camera priors."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


GRAPH_DIR = Path(__file__).resolve().parents[1] / "workflows/custom-h3-orbit-worldmirror"
WM_REV = "df9988efb87bfc0f4947eb3889411cf957478b06"


def profile_files(profile="orbit"):
    graph = json.loads((GRAPH_DIR/"orbit_api.json").read_text(encoding="utf8"))
    models = json.loads((GRAPH_DIR/"models.json").read_text(encoding="utf8"))
    if profile == "camera-motion":
        adapter = json.loads((GRAPH_DIR/"camera-motion.json").read_text(encoding="utf8"))
        models["models"][-1] = adapter
        graph["orbit"]["inputs"].update(lora_name=adapter["filename"], strength_model=0.9)
        cond = graph["condition"]["inputs"]
        cond.pop("last_frame")
        cond["prompt"] = ("camera motion, a fixed arrangement of geometric objects in a quiet room, "
                          "slow sideways dolly and gentle push-in past the doorway, visible parallax "
                          "between nearby objects and the far wall, constant environment and illumination, "
                          "no cuts, no changes to the positions or shapes of objects")
    elif profile != "orbit":
        raise ValueError("unknown tested-candidate camera profile")
    return graph, models


def indices(total=73, count=16, closed=True):
    """Uniform phase sampling on a closed loop: the duplicate closure is never sampled."""
    if not 2 <= count < total:
        raise ValueError("not enough distinct orbit phases")
    return [i * (total - 1) // (count if closed else count - 1) for i in range(count)]


def select_views(source, target, *, closed=True):
    from PIL import Image

    source, target = Path(source), Path(target)
    if target.exists():
        raise FileExistsError(target)
    paths = sorted((p for p in source.glob("*.png")), key=lambda p: p.name)
    match = [re.fullmatch(r"frames_(\d+)_?\.png", p.name) for p in paths]
    if len(paths) != 73 or not all(match):
        raise ValueError("require exactly one 73-frame Comfy SaveImage sequence (frames_NNNNN_.png)")
    ordered = sorted((int(m[1]), p) for m, p in zip(match, paths))
    if [n for n, _ in ordered] != list(range(ordered[0][0], ordered[0][0] + 73)):
        raise ValueError("non-contiguous frame numbers")
    target.parent.mkdir(parents=True, exist_ok=True)
    rows, hashes = [], set()
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        build = Path(tmp) / "views"
        build.mkdir()
        for i in indices(closed=closed):
            p = ordered[i][1]
            with Image.open(p) as im:
                if im.format != "PNG" or im.size != (768, 768):
                    raise ValueError(f"unexpected frame dimensions or format: {p.name}")
                rgb = im.convert("RGB")
                signature = hashlib.sha256(rgb.tobytes()).digest()
            if signature in hashes:
                raise ValueError(f"exact duplicate selected frame: {p.name}; check camera motion")
            hashes.add(signature)
            dest = build / f"view_{len(rows):02}.png"
            shutil.copyfile(p, dest)
            rows.append({"index": i, "file": dest.name, "source": p.name,
                         "sha256": hashlib.sha256(dest.read_bytes()).hexdigest()})
        build.rename(target)
    return {"frames": rows, "trajectory": "estimated; no camera prior", "input_frames": 73,
            "nominal_fps": 24, "selected": len(rows), "closed_loop": closed}


def ply_vertices(path):
    with Path(path).open("rb") as f:
        if f.readline(128).strip() != b"ply":
            raise ValueError(f"invalid PLY: {path}")
        count = 0
        for _ in range(256):
            line = f.readline(512)
            if line.startswith(b"element vertex "):
                count = int(line.split()[-1])
            if line.strip() == b"end_header":
                if count > 0 and f.read(1):
                    return count
                break
    raise ValueError(f"empty or malformed PLY: {path}")


def camera_baseline(c2w, median_depth, min_ratio=0.01):
    """Scale-invariant translation diameter, not a proof of camera calibration."""
    import numpy as np

    c2w = np.asarray(c2w, dtype=float)
    if c2w.ndim != 3 or c2w.shape[1:] != (4, 4) or len(c2w) < 2 or not np.isfinite(c2w).all():
        raise ValueError("invalid cameras")
    rotations = c2w[:, :3, :3]
    if (not np.allclose(c2w[:, 3], [0, 0, 0, 1], atol=1e-5)
            or not np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-3)
            or (np.linalg.det(rotations) <= 0).any()):
        raise ValueError("invalid camera-to-world rigid transforms")
    if not np.isfinite(median_depth) or median_depth <= 0 or not 0 < min_ratio < 1:
        raise ValueError("invalid depth or baseline threshold")
    centers = c2w[:, :3, 3]
    diameter = float(np.linalg.norm(centers[:, None] - centers[None, :], axis=-1).max())
    ratio = float(diameter / median_depth)
    return {"translation_diameter": diameter, "median_scene_depth": float(median_depth),
            "baseline_depth_ratio": ratio, "min_baseline_depth_ratio": min_ratio,
            "nondegenerate_translation_candidate": ratio >= min_ratio,
            "metric_scale_verified": False, "camera_pose_accuracy_verified": False}


def inspect_outputs(folder, count, *, require_baseline=False):
    import numpy as np
    from PIL import Image

    root = Path(folder)
    cams = json.loads((root / "camera_params.json").read_text(encoding="utf8"))
    if count < 2 or cams.get("num_cameras") != count:
        raise ValueError("wrong number of estimated cameras")
    for kind, size in (("intrinsics", 3), ("extrinsics", 4)):
        entries = cams[kind]
        if len(entries) != count or [e["camera_id"] for e in entries] != list(range(count)):
            raise ValueError(f"missing or unordered {kind}")
        for entry in entries:
            matrix = np.array(entry["matrix"], dtype=float)
            if matrix.shape != (size, size) or not np.isfinite(matrix).all():
                raise ValueError(f"bad {kind} matrix")
            if size == 3 and min(matrix[0, 0], matrix[1, 1]) <= 0:
                raise ValueError("invalid focal length")
    positive, medians = [], []
    for i in range(count):
        depth = np.load(root / "depth" / f"depth_{i:04}.npy", allow_pickle=False)
        if depth.ndim != 2 or not depth.size:
            raise ValueError(f"bad depth shape at {i}")
        ratio = float(np.mean(np.isfinite(depth) & (depth > 0)))
        if ratio == 0:
            raise ValueError(f"no valid depths at {i}")
        with Image.open(root / "normal" / f"normal_{i:04}.png") as normal:
            if normal.size != tuple(depth.shape[::-1]):
                raise ValueError(f"depth/normal size mismatch at {i}")
            normal.verify()
        positive.append(ratio)
        medians.append(float(np.median(depth[np.isfinite(depth) & (depth > 0)])))
    baseline = camera_baseline([x["matrix"] for x in cams["extrinsics"]], np.median(medians))
    if require_baseline and not baseline["nondegenerate_translation_candidate"]:
        raise ValueError("predicted cameras lack translation relative to scene depth; reject 3DGS/mesh")
    return {"cameras": count, "camera_baseline": baseline, "point_vertices": ply_vertices(root / "points.ply"),
            "gaussians": ply_vertices(root / "gaussians.ply"),
            "min_positive_finite_depth_fraction": min(positive),
            "quality_gate": "structural only; inspect novel views before using as scene",
            "mesh": False, "trained_3dgs": False}


def mirror(src, weights, frames, output):
    import os
    import sys

    src, weights, frames, output = [Path(x).resolve() for x in (src, weights, frames, output)]
    head = subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip()
    if head != WM_REV:
        raise ValueError(f"expected pinned HY-World revision {WM_REV}, got {head}")
    if not (weights / "HY-WorldMirror-2.0").is_dir():
        raise ValueError("expected local model root containing HY-WorldMirror-2.0")
    if sorted(p.name for p in frames.iterdir()) != [f"view_{i:02}.png" for i in range(16)]:
        raise ValueError("use select output; exactly 16 PNGs required")
    if output.exists():
        raise FileExistsError(output)
    module = "hyworld2.worldrecon.pipeline"
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    subprocess.run([sys.executable, "-m", module, "--input_path", str(frames),
                    "--strict_output_path", str(output), "--pretrained_model_name_or_path",
                    str(weights), "--enable_bf16", "--target_size", "518",
                    "--sky_mask_source", "model", "--save_sky_mask"], cwd=src, env=env, check=True)
    result = inspect_outputs(output, 16, require_baseline=True)
    files = {}
    for p in sorted(output.rglob("*")):
        if p.is_file():
            with p.open("rb") as f:
                files[p.relative_to(output).as_posix()] = [
                    p.stat().st_size, hashlib.file_digest(f,"sha256").hexdigest()]
    (output/"manifest.json").write_text(json.dumps(files,indent=2),encoding="utf8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="action", required=True)
    s = cmds.add_parser("select")
    s.add_argument("source")
    s.add_argument("target")
    s.add_argument("--open-trajectory", action="store_true")
    a = cmds.add_parser("inspect")
    a.add_argument("output")
    a.add_argument("--count", type=int, default=16)
    a.add_argument("--require-baseline", action="store_true")
    m = cmds.add_parser("mirror")
    for key in ("src", "weights", "frames", "output"):
        m.add_argument(key)
    args = parser.parse_args()
    if args.action == "select":
        receipt = select_views(args.source, args.target, closed=not args.open_trajectory)
    elif args.action == "mirror":
        receipt = mirror(args.src, args.weights, args.frames, args.output)
    else:
        receipt = inspect_outputs(args.output, args.count, require_baseline=args.require_baseline)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
