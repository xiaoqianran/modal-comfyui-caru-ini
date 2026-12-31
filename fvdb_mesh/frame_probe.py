"""Private, bounded two-model test in one US PRO 6000 function. No deployed endpoint."""
import json
import os
import subprocess
import sys
from pathlib import Path

import modal
from .frame_stage import APP, STORE, WEIGHTS
from .modal_run import torch_url, vision_url, core_url, uv

COMMIT = "bd53ee7d7c2c3f686139675b4e5182374fce0831"
app = modal.App(APP)
vol = modal.Volume.from_name(STORE)
base = (modal.Image.debian_slim(python_version="3.11").apt_install("libgomp1","libgl1","libglib2.0-0","libvulkan1")
    .uv_pip_install(torch_url, vision_url, core_url, "setuptools<81", "wheel", uv_version=uv)
    .uv_pip_install("numpy==1.26.4","pillow==11.3.0","scipy==1.13.0","safetensors==0.5.3",
        "pyyaml==6.0.3","opencv-python-headless==4.11.0.86","pypose==0.9.5","trimesh==4.12.2",
        extra_options="--only-binary :all:",uv_version=uv)
    .env({"WM_BACKEND":"torch","DELTA3R_BACKEND":"torch","HF_HUB_OFFLINE":"1","PYTHONPATH":"/opt/wm3:/root",
          "OMP_NUM_THREADS":"4","OPENBLAS_NUM_THREADS":"4","MKL_NUM_THREADS":"4"}))
if modal.is_local():
    checkout = Path(os.environ["WM_CHECKOUT"])
    if subprocess.check_output(["git","-C",str(checkout),"rev-parse","HEAD"],text=True).strip()!=COMMIT:
        raise ValueError("unexpected upstream commit")
    for package in ("worldmirror3","delta3r","wm_common"):
        def ignored(p):
            return "__pycache__" in p.parts or p.suffix in {".pyc",".pyo"}
        base = base.add_local_dir(checkout/package, "/opt/wm3/"+package, ignore=ignored)
base = base.add_local_python_source("fvdb_mesh")

@app.function(image=base, cpu=2,memory=4096,region="us",timeout=180,retries=0)
def imports():
    import importlib.metadata as md
    import torch, torchvision, triton, fvdb
    from worldmirror3.pipeline import WorldMirrorPipeline
    from worldmirror3.runtime.model import load_model
    from worldmirror3.runtime.masks import compute_filter_mask
    from worldmirror3.models.worldmirror import WorldMirror
    from delta3r.models.delta3r import Delta3R
    from delta3r.pipeline import Delta3RPipeline
    from wm_common.utils.export import export_sequence
    from .benchmark import grid_scale
    from .analytic_room import depth_error
    assert hasattr(fvdb.Grid,"marching_cubes")
    caps = torch._C._cuda_getArchFlags()
    assert "sm_120" in caps, caps
    return json.dumps({"torch":str(torch.__version__),"arch":str(caps),"vision":str(torchvision.__version__),"fvdb":md.version("fvdb-core")})

@app.function(image=base,volumes={"/data":vol},gpu="RTX-PRO-6000",region="us",cpu=4,memory=32768,
              min_containers=0,max_containers=1,buffer_containers=0,scaledown_window=2,
              single_use_containers=True,retries=0,startup_timeout=100,timeout=760)
def run():
    import tempfile,time
    import numpy as np
    import torch
    from .analytic_room import render
    vol.reload()
    if torch.cuda.get_device_capability()!=(12,0) or "PRO 6000" not in torch.cuda.get_device_name():
        raise RuntimeError("expected a single SM120 PRO 6000")
    for model,(_,_,_,size) in WEIGHTS.items():
        if (Path("/data/weights")/model/"model.safetensors").stat().st_size != size:
            raise ValueError("stage not ready")
    start=time.monotonic()
    output=Path("/data/probe-bd53-v1")
    output.mkdir(exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        truth=render(folder/"images")
        np.save(folder/"truth.npy",truth)
        for model in WEIGHTS:
            cmd=[sys.executable,"-m","fvdb_mesh.frame_worker",model,str(folder),str(output)]
            subprocess.run(cmd,check=True,timeout=max(1,int(710-(time.monotonic()-start))),cwd="/root")
            vol.commit()
            print("MODEL_ACCEPTANCE",model,(output/f"{model}.json").read_text(),flush=True)
    return {k: json.loads((output/f"{k}.json").read_text()) for k in WEIGHTS}

@app.local_entrypoint()
def main(mode: str="imports"):
    if mode=="imports":
        print(json.dumps(imports.remote(),ensure_ascii=False))
    elif mode=="accept":
        print("CPU_PREFLIGHT",imports.remote(),flush=True)
        call=run.spawn()
        print("GPU_CALL",call.object_id,flush=True)
        print(json.dumps(call.get(),ensure_ascii=False))
    else: raise ValueError("expected imports or run")
