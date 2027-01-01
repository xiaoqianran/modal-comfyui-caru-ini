"""Regional WM2 + direct fVDB, consuming a verified 16-view Orbit receipt.

CPU preflight only by default; no US model/output Volume, snapshot or public API.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import hashlib
from scripts.world_region_policy import placement_options, require_region
from .wheels import torch_url as TORCH, vision_url as VISION, core_url as CORE

def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

REPO = Path(__file__).resolve().parents[1]
REMOTE = "/tmp/world-mirror"
SOURCE="df9988efb87bfc0f4947eb3889411cf957478b06"


def image():
    import modal
    return (modal.Image.debian_slim(python_version="3.11")
        .apt_install("libgomp1", "libgl1", "libglib2.0-0", "libvulkan1")
        .uv_pip_install(TORCH,VISION,CORE,"setuptools<81","wheel",uv_version="0.14.0")
        .apt_install("git","ffmpeg")
        .uv_pip_install("numpy==1.26.4","pillow==11.3.0","scipy==1.13.0",
            "opencv-python-headless==4.11.0.86","safetensors==0.5.3","gsplat==1.5.3",
            "einops","omegaconf","huggingface-hub==1.33.0","hf-xet","trimesh==4.12.2",
            "matplotlib","plyfile==1.1.2","imageio","imageio-ffmpeg","imagesize","decord","timm==1.0.11",
            uv_version="0.14.0",extra_options="--only-binary :all:")
        .run_commands("git init /opt/hyworld && git -C /opt/hyworld remote add origin https://github.com/Tencent-Hunyuan/HY-World-2.0.git",
            "git -C /opt/hyworld sparse-checkout init --cone && git -C /opt/hyworld sparse-checkout set hyworld2/worldrecon",
            f"git -C /opt/hyworld fetch --depth 1 origin {SOURCE} && git -C /opt/hyworld checkout --detach FETCH_HEAD",
            f"test $(git -C /opt/hyworld rev-parse HEAD) = {SOURCE}")
        .uv_pip_install("requests",uv_version="0.14.0"))


def run(mode, inputs=None, output=None, confirmed=False, *, sandbox=None):
    import modal
    gpu=mode=="accept"
    if gpu:
        if not confirmed or not inputs or not output:
            raise ValueError("accept requires explicit licensed region and verified local storage")
        inputs,output=Path(inputs),Path(output)
        if output.exists(): raise FileExistsError(output)
        receipt=json.loads((inputs/"receipt.json").read_text())
        names=[x["file"] for x in receipt["frames"]]
        actual=sorted(p.name for p in (inputs/"views").glob("*.png"))
        if len(names)!=16 or names!=actual:
            raise ValueError("expected exactly the verified sorted 16-view receipt")
        for row in receipt["frames"]:
            if digest(inputs/"views"/row["file"])!=row["sha256"]:
                raise ValueError("input image SHA mismatch")
    limit=600 if gpu else 220
    sb = sandbox
    if sb is None:
        app=modal.App.lookup("worldmirror-fvdb-regional-scratch",create_if_missing=True)
        with modal.enable_output():
            sb=modal.Sandbox.create("sleep",str(limit),app=app,image=image(),**placement_options(),
                 gpu="RTX-PRO-6000" if gpu else None, cpu=4 if gpu else 2,
                 memory=(8192,32768) if gpu else 4096,timeout=limit)
    try:
        process=sb.exec("printenv","MODAL_REGION")
        region=process.stdout.read().strip()
        if process.wait():
            raise RuntimeError("cannot determine placement")
        require_region(region)
        print("PLACEMENT",region,flush=True)
        if sb.exec("mkdir", "-p", REMOTE + "/fvdb_mesh", REMOTE + "/views").wait():
            raise RuntimeError("cannot create scratch directories")
        for file,dest in ((REPO/"scripts/world_orbit.py","world_orbit.py"),
                          (REPO/"scripts/world_region_policy.py","world_region_policy.py"),
                          (REPO/"fvdb_mesh/worldmirror2_sandbox_worker.py","worker.py"),
                          *((REPO/"fvdb_mesh"/name,"fvdb_mesh/"+name) for name in ("__init__.py","prepare.py","benchmark.py","direct.py"))):
            sb.filesystem.copy_from_local(file,REMOTE+"/"+dest)
        if gpu:
            sb.filesystem.copy_from_local(inputs/"receipt.json",REMOTE+"/image-receipt.json")
            for name in names:
                sb.filesystem.copy_from_local(inputs/"views"/name,REMOTE+"/views/"+name)
        process=sb.exec("python",REMOTE+"/worker.py","run" if gpu else "preflight",timeout=limit-20)
        for line in process.stdout: print(line,end="",flush=True)
        if process.wait():
            print(process.stderr.read()[-1800:],flush=True)
            raise RuntimeError("WM2 scratch worker did not succeed")
        if gpu:
            report=json.loads(sb.filesystem.read_text(REMOTE+"/report.json"))
            output.mkdir(parents=True,exist_ok=False)
            for name,expected in report["artifacts"].items():
                path=Path(name)
                if path.is_absolute() or ".." in path.parts or expected["bytes"]>5*1024**3:
                    raise ValueError("invalid artifact")
                dest=output/path
                dest.parent.mkdir(parents=True, exist_ok=True)
                sb.filesystem.copy_to_local(REMOTE+"/"+name,dest)
                if dest.stat().st_size!=expected["bytes"] or digest(dest)!=expected["sha256"]:
                    raise ValueError("output SHA mismatch")
            (output/"report.json").write_text(json.dumps(report,indent=2))
    finally:
        if sandbox is None:
            sb.terminate()
            print("SANDBOX_TERMINATED",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("preflight","accept"))
    p.add_argument("--inputs",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--confirm-licensed-use-and-local-storage","--confirm-licensed-jp-and-china-local",dest="confirmed",action="store_true")
    args=p.parse_args()
    if args.mode=="accept":
        if not args.confirmed or not args.inputs or not args.output:
            p.error("accept requires explicit licensed use/local region, verified H3 inputs, and output")
        run("preflight")
    run(args.mode,args.inputs,args.output,args.confirmed)


if __name__=="__main__":
    main()
