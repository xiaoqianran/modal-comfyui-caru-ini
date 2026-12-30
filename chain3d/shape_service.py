"""One VecShape pipeline in its own pinned Transformers environment."""
import os
import sys
import time
from pathlib import Path

sys.path.append("/opt")
import torch
from vecshape import VecShapePipeline
import vecshape_runner as runner


def install_grid_cache(pipeline):
    """Reuse only the point-independent projection within one decoder grid."""
    sample = pipeline.grid.sample
    metrics = {}

    def wrapped(field, features):

        metrics.clear()
        metrics.update(hits=0, misses=0)
        norm, project = field.norm0.forward, field.key_value.forward
        normalized = projected = None

        def normalized_once(x):
            nonlocal normalized
            if x is not features:
                return norm(x)
            if normalized is None:
                normalized = norm(x)
            return normalized

        def project_once(x):
            nonlocal projected
            if normalized is None or x is not normalized:
                return project(x)
            if projected is None:
                projected = project(x)
                metrics["misses"] += 1
            else:
                metrics["hits"] += 1
            return projected

        field.norm0.forward = normalized_once
        field.key_value.forward = project_once
        try:
            return sample(field, features)
        finally:
            field.norm0.forward = norm
            field.key_value.forward = project

    pipeline.grid.sample = wrapped
    return metrics


def main(root, weights, encoder):
    from flash_attn import flash_attn_func
    from importlib.metadata import version
    if torch.cuda.get_device_capability(0) != (12, 0):
        raise RuntimeError("Expected PRO6000 SM120")
    q = torch.zeros((1, 4, 1, 64), device="cuda", dtype=torch.float16)
    if not torch.isfinite(flash_attn_func(q,q,q)).all():
        raise RuntimeError("FlashAttention probe failed")
    index = runner.verify_config(weights)
    started = time.monotonic()
    pipeline = VecShapePipeline.from_pretrained(weights, local_files_only=True).to("cuda")
    pipeline.vision = dict(pipeline.vision, model=str(encoder))
    grid = install_grid_cache(pipeline)
    with runner.resident_pipeline(pipeline, torch) as groups:
        resident = runner.resident_weights(groups)
        load = time.monotonic() - started
        for seq, line in enumerate(sys.stdin):
            job = line.strip()
            if len(job) != 32 or any(c not in "0123456789abcdef" for c in job):
                raise ValueError("Invalid job")
            folder = root/job
            start = time.monotonic()
            mesh = pipeline(image=str(folder/"reference.png"), seed=42)
            torch.cuda.synchronize()
            export = time.monotonic()
            handoff = runner.write_binary_ply(mesh, folder/"shape.ply")
            faces, vertices = len(mesh.faces), len(mesh.vertices)
            del mesh
            if not faces or runner.resident_weights(groups) != resident:
                raise RuntimeError("Invalid geometry or unexpected model eviction")
            torch.cuda.empty_cache()
            runner.publish_receipt(folder/"shape.json", dict(
                grid_cache=dict(grid), worker_pid=os.getpid(), job=job, sequence=seq, source=runner.VECSHAPE_SOURCE,
                status="passed", resident=resident, load_seconds=load if seq==0 else 0,
                sampling=index["sampling"], grid=runner.VECSHAPE_GRID, seed=42,
                versions={n:version(n) for n in ("torch","flash-attn","transformers","tokenizers","scikit-image","trimesh")},
                precision="official DiT FP16 linear / original norm&decoder / CUDA FP16 autocast",
                target_faces=None, faces=faces, vertices=vertices, handoff=handoff,
                seconds=export-start, export_seconds=time.monotonic()-export))


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
