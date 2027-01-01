"""Private VecShape -> Direct3D-V3 1.1 -> SUPRA-Tex Comfy graph.
Default is a local dry plan; no Modal contact until explicit --execute.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys

HERE = Path(__file__).resolve().parent
NATIVE = HERE / "native"
APP_NAME = "comfy-vec-direct11-supra"
VOLUME_NAME = "model-store"
KERNEL_VOLUME_NAME = "comfy-chain3d-triton"
COMFY_SOURCE = "908b255d84823bcd8449ce149bdd1ef3706a6490"
GPU = "RTX-PRO-6000"
# Preserve the historical successful lane's RAM request and kernel ABI until
# independently measured. Lower memory or another GPU needs a real A/B.
GPU_OPTION = dict(cpu=8, memory=98304, gpu=GPU, timeout=1200, startup_timeout=300)
CPU_OPTION = dict(cpu=3, memory=16384, timeout=600, startup_timeout=300)
COMMON_OPTION = dict(max_containers=1, min_containers=0, buffer_containers=0,
                     retries=0, scaledown_window=2)

def verify_sources():
    manifest = json.loads((NATIVE/"SOURCES.json").read_text(encoding="utf-8"))
    expected = set(manifest["files"])
    actual = {p.relative_to(NATIVE).as_posix() for p in NATIVE.rglob("*")
              if p.is_file() and p.name!="SOURCES.json" and "__pycache__" not in p.parts
              and p.suffix not in {".pyc", ".pyo"}}
    if actual != expected:
        raise RuntimeError("Native source set differs from pinned migration receipt")
    for rel, record in manifest["files"].items():
        digest = hashlib.sha256((NATIVE/rel).read_bytes()).hexdigest()
        if digest != record["sha256"]:
            raise RuntimeError("Native source hash mismatch: "+rel)
    # Namespace isolated by our *actual* packaged native code, not the mutable
    # sibling repository or an old executable cache of unclear source identity.
    return hashlib.sha256((NATIVE/"SOURCES.json").read_bytes()).hexdigest()

def runtime_identity(native_digest):
    names=("app3d.py","worker3d.py","engine.py","nodes.py","shape_service.py","sparse_windows.py",
           "01_shape.json","02_direct.json","03_supra.json","merged.json")
    content={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in names}
    return hashlib.sha256(json.dumps(dict(native=native_digest,comfy=COMFY_SOURCE,graph=content),
                                    sort_keys=True).encode()).hexdigest()

def native_imports():
    if str(NATIVE) not in sys.path:
        sys.path.insert(0,str(NATIVE))
    from build_pins import image_commands
    return image_commands

def build_commands():
    image_commands = native_imports()
    return image_commands("sprint3d","vecshape")+[
        f"git init /opt/ComfyUI && cd /opt/ComfyUI && git remote add origin https://github.com/Comfy-Org/ComfyUI.git && git fetch --depth 1 origin {COMFY_SOURCE} && git checkout --detach FETCH_HEAD && test $(git rev-parse HEAD) = {COMFY_SOURCE}",
        "uv venv /opt/graph && uv pip install --python /opt/graph/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 torchvision==0.25.0",
        "uv pip install --python /opt/graph/bin/python -r /opt/ComfyUI/requirements.txt",
    ]

def plan(args, data=None):
    source_digest=verify_sources()
    build=build_commands()
    spec=json.loads((NATIVE/"model.vecshape.candidate.json").read_text(encoding="utf-8"))
    lock=json.loads((NATIVE/"weight-lock.vecshape.json").read_text(encoding="utf-8"))
    from wangp_runner import check_image
    return dict(status="plan", execute=args.execute, app=APP_NAME,
        action="deploy" if args.deploy else ("remote" if args.remote else "ephemeral"),
        input=check_image(data) if data is not None else None,
        required_cache=spec["cache_directory"], volume=VOLUME_NAME,
        volume_version=2, mount_subpath="/inference",
        locked_files=sum(len(group) for group in lock.values()),
        locked_bytes=sum(entry["size"] for group in lock.values() for entry in group.values()),
        native_sha256=source_digest, runtime_sha256=runtime_identity(source_digest),
        comfy_source=COMFY_SOURCE, build_commands=build,
        cpu={**CPU_OPTION,**COMMON_OPTION}, gpu={**GPU_OPTION,**COMMON_OPTION},
        gpu_requested=args.gpu, repeat=args.repeat, staged=args.staged,
        experimental_packed=False, research_only=True)

def modal_image(source_digest):
    import modal
    apt=["git","ffmpeg","libgl1","libglib2.0-0","libportaudio2","libsndfile1","build-essential","pkg-config"]
    image=(modal.Image.debian_slim(python_version="3.11")
        .run_commands("apt-get update && apt-get install -y --no-install-recommends "+" ".join(apt)+" && rm -rf /var/lib/apt/lists/*")
        .uv_pip_install("uv"))
    for command in build_commands():
        image=image.run_commands(command)
    image=image.env({"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","PYTHONUNBUFFERED":"1",
                     "PYTHONPATH":"/opt","CHAIN_PACKED":"0","CHAIN_SOURCE_SHA":source_digest,
                     "CHAIN_COMFY_SOURCE":COMFY_SOURCE})
    files=[(NATIVE/"model.vecshape.candidate.json","/opt/wangp-spec.json")]
    files+=[(NATIVE/f,"/opt/"+f) for f in ("wangp_runner.py","uv_atlas.py","vecshape_runner.py","supra_speedups.py","resident_3d.py")]
    for local, remote in files:
        image=image.add_local_file(str(local),remote,copy=False)
    image=image.add_local_dir(str(NATIVE/"runtime"),"/opt/runtime",copy=False,ignore=["**/__pycache__/**","**/*.pyc","**/*.pyo"])
    # Keep graph code separate from the native compatibility subset.
    return image.add_local_dir(str(HERE),"/opt/chain",ignore=["native/**","**/__pycache__/**","**/*.pyc","*.log","*.glb","*.png"])

def build_app(source_digest):
    import modal
    if __package__:
        from .worker3d import check, run
    else:
        from worker3d import check, run
    app=modal.App(APP_NAME)
    volume=modal.Volume.from_name(VOLUME_NAME,version=2)
    mounts={"/data":volume.with_mount_options(sub_path="/inference")}
    image=modal_image(source_digest)
    cpu=app.function(image=image,volumes=mounts,**CPU_OPTION,**COMMON_OPTION)(check)
    kernels=modal.Volume.from_name(KERNEL_VOLUME_NAME,version=2,create_if_missing=True)
    gpu=app.function(image=image,volumes={**mounts,"/kernel-cache":kernels},**GPU_OPTION,**COMMON_OPTION)(run)
    return app,cpu,gpu

def authorize(args):
    if not args.academic_research:
        raise ValueError("Qwen Research weights: --academic-research required")
    if not args.profile or not args.workspace:
        raise ValueError("Explicit --profile and --workspace required for execution")
    if any(os.getenv(k) for k in ("MODAL_TOKEN_ID","MODAL_TOKEN_SECRET","MODAL_SERVER_URL")):
        raise ValueError("Remove token/server overrides before selecting explicit profile")
    os.environ.update(MODAL_PROFILE=args.profile,MODAL_ENVIRONMENT=args.environment)
    import modal
    if modal.Workspace.from_context().hydrate().name!=args.workspace:
        raise RuntimeError("Modal workspace mismatch")
    return modal

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image",type=Path)
    parser.add_argument("--staged",action="store_true")
    parser.add_argument("--gpu",action="store_true")
    choice=parser.add_mutually_exclusive_group()
    choice.add_argument("--deploy",action="store_true")
    choice.add_argument("--remote",action="store_true")
    parser.add_argument("--repeat",type=int,default=1,choices=(1,2))
    parser.add_argument("--profile")
    parser.add_argument("--workspace")
    parser.add_argument("--environment",default="main")
    parser.add_argument("--academic-research",action="store_true")
    parser.add_argument("--execute",action="store_true",help="Explicitly permit paid CPU/GPU/deployment")
    args=parser.parse_args(argv)
    if args.repeat!=1 and not args.gpu: parser.error("--repeat only applies to GPU generation")
    if args.deploy and (args.gpu or args.staged or args.image): parser.error("--deploy only publishes the idle service")
    if args.execute and not args.deploy and args.image is None:
        parser.error("Explicit RGBA reference --image required; no account-specific fixture fallback")
    data=args.image.read_bytes() if args.image else None
    receipt=plan(args,data)
    print("PLAN "+json.dumps(receipt,ensure_ascii=False),flush=True)
    if not args.execute: return
    modal=authorize(args)

    def invoke(gate,generate):
        def call(fn,timeout,*values):
            running=fn.spawn(*values)
            print("CALL_ID",running.object_id,flush=True)
            try:
                return running.get(timeout=timeout)
            except BaseException:
                running.cancel(terminate_containers=True)
                raise
        result=call(gate,900,data)
        if (result.get("status")!="passed" or result.get("source_sha")!=receipt["runtime_sha256"]
                or result.get("comfy_source")!=COMFY_SOURCE):
            raise RuntimeError("CPU receipt does not identify this migrated source; do not use a stale deployment")
        print("CPU_OK",result,flush=True)
        if args.gpu:
            for _ in range(args.repeat):
                print("GPU_OK",call(generate,1500,result,data,args.staged),flush=True)

    with modal.enable_output():
        if args.remote:
            invoke(*(modal.Function.from_name(APP_NAME,name,environment_name=args.environment) for name in ("check","run")))
            return
        app,cpu,gpu=build_app(receipt["runtime_sha256"])
        if args.deploy:
            app.deploy(environment_name=args.environment)
        else:
            with app.run(environment_name=args.environment):
                print("APP_ID",app.app_id,flush=True)
                invoke(cpu,gpu)

if __name__=="__main__":
    main()
