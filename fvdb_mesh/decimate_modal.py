"""Private, precompiled GPU simplification; no downloadable third-party model assets."""
from pathlib import Path
import hashlib
import json

import modal

APP = "fvdb-world-proxy-qem-v1"
VOLUME = "fvdb-world-proxy-qem-v1-store"
KEY = "/building32"
SOURCE_SHA = "b624dfc68af05008fcb3dd16bc8eece56deec516e4dd8e84d2cb98c7eac5cce5"
image = (modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install(
        "https://download.pytorch.org/whl/cu130/torch-2.10.0%2Bcu130-cp311-cp311-manylinux_2_28_x86_64.whl#sha256=22cfa45e73f1e8c64f4012737987a727d01d152121b93d196b0ca22f39a3f8e3",
        "numpy==2.4.6", "tqdm==4.70.2", "trimesh==5.2.6",
        uv_version="0.14.0", extra_options="--only-binary=:all:")
    .uv_pip_install(
        "https://github.com/PozzettiAndrea/cuda-wheels/releases/download/cumesh-latest/cumesh-0.0.1%2Bcu130torch2.10-cp311-cp311-manylinux_2_35_x86_64.whl#sha256=0c02bce80aae8681abaa5d50ab3816c7bf226a7c93db1626353967eefc3a9d02",
        uv_version="0.14.0", extra_options="--no-deps --only-binary=:all:")
    .add_local_python_source("fvdb_mesh"))
app = modal.App(APP)
vol = modal.Volume.from_name(VOLUME, create_if_missing=True, version=2)

def digest(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

@app.function(image=image, cpu=1, memory=4096, region="us", timeout=240, retries=0)
def preflight():
    import cumesh
    import inspect
    import torch
    from importlib import metadata
    assert all(hasattr(cumesh.CuMesh, x) for x in ("simplify","read","get_connected_components","read_connected_components"))
    assert "return_uvw" in inspect.signature(cumesh.cuBVH.unsigned_distance).parameters
    return {"cuda": torch.version.cuda, "torch": str(torch.__version__),
            "cumesh": metadata.version("cumesh"), "gpu_requested": False}

@app.function(image=image, volumes={"/data":vol}, gpu="RTX-PRO-6000", cpu=8, memory=(16384,32768),
              region="us", timeout=540, startup_timeout=180, min_containers=0, max_containers=1,
              single_use_containers=True, scaledown_window=2, retries=0)
def run():
    from fvdb_mesh.decimate import benchmark
    root = Path("/data") / KEY.lstrip("/")
    p = root / "direct.ply"
    if digest(p) != SOURCE_SHA:
        raise ValueError("source checksum changed")
    result = benchmark(p, root / "out")
    vol.commit()
    return result

@app.local_entrypoint()
def main(mode: str="preflight", source: str="", output: str=""):
    if mode == "preflight":
        print(json.dumps(preflight.remote(),indent=2))
    elif mode == "stage":
        p = Path(source)
        if not source or digest(p) != SOURCE_SHA: raise ValueError("not the validated direct A PLY")
        with vol.batch_upload(force=False) as b:
            b.put_file(p,KEY+"/direct.ply")
        print([(e.path,e.size) for e in vol.listdir(KEY)])
    elif mode == "compare":
        if not output: raise ValueError("output required")
        out = Path(output)
        out.mkdir(parents=True,exist_ok=False)
        result = run.remote()
        (out/"report.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
        for name,sha in result["artifacts"].items():
            if Path(name).name != name: raise ValueError("invalid artifact name")
            p = out/name
            with p.open("wb") as f:
                for chunk in vol.read_file(KEY+"/out/"+name): f.write(chunk)
            if digest(p)!=sha: raise ValueError("corrupt output")
        print(json.dumps(result,indent=2))
    else:
        raise ValueError("mode must be preflight, stage or compare")
