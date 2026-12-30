"""Private, single-GPU ComfyUI research job. No public endpoint."""
from pathlib import Path
import sys, os, json, modal
HERE=Path(__file__).resolve().parent
NATIVE=HERE.parents[1]/"modal-vllm-sglang/models/3d-001-wangp-pixal3d"
sys.path.insert(0,str(NATIVE))
import acceptance
from runtime.serving.modal_setup import runtime_image
from worker3d import check, run
app=modal.App("comfy-vec-direct11-supra")
volume=modal.Volume.from_name("model-store",version=2)
mounts={"/data":volume.with_mount_options(sub_path="/inference")}
sha="908b255d84823bcd8449ce149bdd1ef3706a6490"
commands=acceptance.image_commands("sprint3d","vecshape")+[
 f"git init /opt/ComfyUI && cd /opt/ComfyUI && git remote add origin https://github.com/Comfy-Org/ComfyUI.git && git fetch --depth 1 origin {sha} && git checkout --detach FETCH_HEAD",
 "uv venv /opt/graph && uv pip install --python /opt/graph/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 torchvision==0.25.0",
 "uv pip install --python /opt/graph/bin/python -r /opt/ComfyUI/requirements.txt"]
files=[(NATIVE/"model.vecshape.candidate.json","/opt/wangp-spec.json")]
files+=[(NATIVE/f,"/opt/"+f) for f in ("wangp_runner.py","uv_atlas.py","vecshape_runner.py","supra_speedups.py","resident_3d.py")]
image=runtime_image("debian_slim",python_version="3.11",uv_packages=["uv"],
 apt_packages=["git","ffmpeg","libgl1","libglib2.0-0","libportaudio2","libsndfile1","build-essential","pkg-config"],
 commands=commands,env={"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","PYTHONUNBUFFERED":"1"},files=files)
image=image.add_local_dir(HERE,"/opt/chain",ignore=["**/__pycache__/**","*.log","*.glb","*.png"])
options=dict(image=image,volumes=mounts,max_containers=1,min_containers=0,retries=0,scaledown_window=2)
cpu=app.function(cpu=3,memory=16384,timeout=600,**options)(check)
kernels=modal.Volume.from_name("comfy-chain3d-triton",version=2,create_if_missing=True)
gpu_options={**options,"env":{"CHAIN_PACKED":os.getenv("CHAIN_PACKED","0")},"volumes":{**mounts,"/kernel-cache":kernels}}
gpu=app.function(cpu=8,memory=98304,gpu="RTX-PRO-6000",timeout=1200,**gpu_options)(run)
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--image",type=Path)
    parser.add_argument("--staged",action="store_true")
    parser.add_argument("--gpu",action="store_true")
    parser.add_argument("--deploy",action="store_true")
    parser.add_argument("--remote",action="store_true")
    parser.add_argument("--repeat",type=int,default=1,choices=(1,2))
    args=parser.parse_args()
    data=args.image.read_bytes() if args.image else None
    def invoke(gate,generate):
        result=gate.remote(data)
        print("CPU_OK",result)
        if args.gpu:
            for _ in range(args.repeat):
                print("GPU_OK",generate.remote(result,data,args.staged))
    with modal.enable_output():
        if args.deploy:
            app.deploy()
        elif args.remote:
            invoke(*(modal.Function.from_name(app.name,name) for name in ("check","run")))
        else:
            with app.run():
                invoke(cpu,gpu)
