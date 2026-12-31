"""Opt-in private, bounded VGGT / DA3 comparison on a single SM120 PRO 6000."""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from uuid import uuid4

import modal

from .modal_run import torch_url, vision_url, core_url, uv
from .native_specs import MODELS
from .native_stage import PAIR, STORE

VGGT="a288dd0f14786c93483e45524328726ab7b1b4ce"
DA3="3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"

app=modal.App("native-depth-fvdb-baselines")
vol=modal.Volume.from_name(STORE,version=2,create_if_missing=True)
def source(repo, rev, dest):
    return (f"git init -q {dest} && git -C {dest} fetch -q --depth=1 https://github.com/{repo}.git {rev}"
            f" && git -C {dest} checkout -q --detach {rev} && test $(git -C {dest} rev-parse HEAD) = {rev}")
# Neither gsplat nor a custom CUDA compiler is necessary for direct predicted depth.
# DA3's API eagerly imports some export libraries, even when no export is requested.
image=(modal.Image.debian_slim(python_version="3.11").apt_install("libgomp1","libgl1","libglib2.0-0","libvulkan1")
    .uv_pip_install(torch_url, vision_url, core_url, "setuptools<81", "wheel", uv_version=uv)
    .uv_pip_install("numpy==1.26.4","pillow==11.3.0","trimesh==4.12.2","huggingface-hub==1.33.0",
        "safetensors==0.5.3","einops>=0.8,<0.9","opencv-python-headless==4.11.0.86","scipy==1.13.0",
        "omegaconf==2.3.0","addict==2.4.0","evo>=1.30,<2","e3nn>=0.5,<0.6",
        "moviepy==1.0.3","matplotlib>=3.8,<4","plyfile>=1.0,<1.2","pycolmap>=3.11,<4",
        uv_version=uv)
    .apt_install("git")
    .run_commands(source("facebookresearch/vggt",VGGT,"/opt/vggt"),
                  source("ByteDance-Seed/Depth-Anything-3",DA3,"/opt/da3"))
    .env({"PYTHONPATH":"/root:/opt/vggt:/opt/da3/src","HF_HUB_OFFLINE":"1","MPLBACKEND":"Agg",
          "OMP_NUM_THREADS":"4","OPENBLAS_NUM_THREADS":"4","MKL_NUM_THREADS":"4"}))
image=image.add_local_python_source("fvdb_mesh")

@app.function(image=image,cpu=2,memory=4096,timeout=180,retries=0)
def preflight():
    import torch, torchvision, fvdb, numpy
    from depth_anything_3.api import DepthAnything3
    from depth_anything_3.registry import MODEL_REGISTRY
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    from fvdb_mesh.native_baselines import bundle
    assert torch.__version__.startswith("2.14.1+cu130") and "sm_120" in torch._C._cuda_getArchFlags()
    assert callable(bundle) and callable(pose_encoding_to_extri_intri) and hasattr(fvdb.Grid,"marching_cubes")
    return {"torch":str(torch.__version__),"vision":str(torchvision.__version__),"da3_configs":list(MODEL_REGISTRY)}

@app.function(image=image,gpu="RTX-PRO-6000",cpu=4,memory=32768,timeout=780,startup_timeout=90,
              max_containers=1,min_containers=0,buffer_containers=0,single_use_containers=True,
              retries=0,scaledown_window=2,volumes={"/data":vol})
def accept(run_id):
    import numpy as np
    import torch
    from .analytic_room import render
    from .prepare import digest
    vol.reload()
    if torch.cuda.device_count()!=1 or torch.cuda.get_device_capability()!=(12,0) or "PRO 6000" not in torch.cuda.get_device_name():
        raise RuntimeError("unexpected GPU")
    out=Path("/data/results")/run_id
    out.mkdir(parents=True,exist_ok=False)
    for name in PAIR:
        root=Path("/data/weights")/name
        receipt=json.loads((root/"verified.json").read_text())
        _,rev,size,sha=MODELS[name]
        if receipt!={"revision":rev,"weights_sha256":sha,"config_sha256":digest(root/"config.json")} or (root/"model.safetensors").stat().st_size!=size:
            raise ValueError("stage and verify weights first")
    start=time.monotonic()
    reports={}
    with tempfile.TemporaryDirectory() as t:
        work=Path(t); images=work/"images"; truth=work/"truth.npy"
        np.save(truth,render(images))
        for name in PAIR:
            cmd=[sys.executable,"-m","fvdb_mesh.native_baselines",name,str(Path("/data/weights")/name),str(images),str(out/name),"--truth",str(truth)]
            subprocess.run(cmd,check=True,timeout=max(1,740-(time.monotonic()-start)))
            vol.commit()
            reports[name]=json.loads((out/name/"report.json").read_text())
    if reports[PAIR[0]]["input_sha256"]!=reports[PAIR[1]]["input_sha256"]:
        raise ValueError("mismatched benchmark inputs")
    return {"path":str(out),"reports":reports}

@app.local_entrypoint()
def main(mode:str="imports"):
    if mode=="imports": result=preflight.remote()

    elif mode=="accept":
        print("CPU preflight",preflight.remote(),flush=True)
        call=accept.spawn(uuid4().hex)
        print("CALL",call.object_id,flush=True)
        result=call.get()
    else: raise ValueError("choose imports or accept")
    print(json.dumps(result,indent=2))
