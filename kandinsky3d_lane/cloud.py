"""Unhydrated Modal definitions. Importing these does not create an App."""
import os
from pathlib import Path
import modal
from .contracts import GPU_TIMEOUT, gpu_profile, cache_keys
from .stage import STORE

HERE=Path(__file__).resolve().parent
pkg=lambda image: image.add_local_dir(HERE,"/root/kandinsky3d_lane",copy=True)
# Preparation and GPU are separate Apps: checking DINO permission never builds the CUDA image.
prep=modal.App("kandi-weights")
public=modal.App("kandi-public-texture-weights")
abi=modal.App("kandi-wheel-probe")
gpu=modal.App("kandi-sm120")
abi_l40s=modal.App("kandi-wheel-probe-sm89")
gpu_l40s=modal.App("kandi-sm89")
vol=modal.Volume.from_name(STORE,create_if_missing=True,version=2)
cheap=pkg(modal.Image.debian_slim(python_version="3.12").uv_pip_install("huggingface-hub==0.35.3","hf-xet>=1.1,<2"))
shared=dict(min_containers=0,max_containers=1,buffer_containers=0,retries=0,scaledown_window=2,single_use_containers=True)
source=modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04",add_python="3.12").entrypoint([])
common=(source.apt_install("git","curl","xz-utils","build-essential","libgl1","libglib2.0-0","libxrender1",
                          "libxi6","libxkbcommon0","libxxf86vm1","libsm6","libxfixes3","libgomp1","libegl1")
        .add_local_file(HERE/"build.sh","/opt/kandi-build.sh",copy=True)
        .run_commands("timeout 180 bash /opt/kandi-build.sh sources")
        .add_local_file(HERE/"requirements-linux-py312.lock","/opt/kandi-linux.lock",copy=True)
        .run_commands("timeout 360 bash /opt/kandi-build.sh deps"))
native=(common.run_commands("timeout 600 bash /opt/kandi-build.sh flex")
        .run_commands("timeout 1500 bash /opt/kandi-build.sh ops")
        .run_commands("timeout 90 bash /opt/kandi-build.sh package")
        .run_commands("timeout 150 bash /opt/kandi-build.sh install")
        .add_local_file(HERE/"patch_blender.py","/opt/kandi-patch-blender.py",copy=True)
        .add_local_file(HERE/"blender-candidate.sh","/opt/kandi-blender-candidate.sh",copy=True)
        .run_commands("timeout 300 bash /opt/kandi-blender-candidate.sh")
        # Keep the validated large renderer layer immutable; repair the stale
        # pip wheel bytecode in its own small, reusable image layer.
        .add_local_file(HERE/"stabilize_blender_bytecode.py","/opt/kandi-stabilize-blender.py",copy=True)
        .run_commands("timeout 30 python /opt/kandi-stabilize-blender.py"))
engine=pkg(native.env({"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","PYTORCH_CUDA_ALLOC_CONF":"expandable_segments:True",
                       "BLENDER_PATH":"/opt/blender-5.3.1-linux-x64/blender","OMP_NUM_THREADS":"4",
                       "TRITON_CACHE_DIR":"/data/kandinsky3d/triton/py312-cu128-t271-sm120-9e93523"}))

# SM89 forks only after common sources and 101 locked binary wheels.
# Keep SM120's existing compiled and Blender layers byte-for-byte reusable.
native89=(common.add_local_file(HERE/"arch_adapter.py","/opt/kandi-arch-adapter.py",copy=True)
    .run_commands("python /opt/kandi-arch-adapter.py build /opt/kandi-build.sh /opt/kandi-build-sm89.sh")
    .run_commands("timeout 600 bash /opt/kandi-build-sm89.sh flex")
    .run_commands("timeout 1500 bash /opt/kandi-build-sm89.sh ops")
    .run_commands("timeout 90 bash /opt/kandi-build-sm89.sh package")
    .run_commands("timeout 150 bash /opt/kandi-build-sm89.sh install")
    .add_local_file(HERE/"patch_blender.py","/opt/kandi-patch-blender.py",copy=True)
    .add_local_file(HERE/"blender-candidate.sh","/opt/kandi-blender-candidate.sh",copy=True)
    .run_commands("timeout 300 bash /opt/kandi-blender-candidate.sh")
    .add_local_file(HERE/"stabilize_blender_bytecode.py","/opt/kandi-stabilize-blender.py",copy=True)
    .run_commands("timeout 30 python /opt/kandi-stabilize-blender.py")
    .run_commands(
        "p=$(python -c 'import importlib.util; from pathlib import Path; print(Path(importlib.util.find_spec(\"kandinsky3d\").origin).parent/\"rendering/blender_six_view.py\")'); "
        'python /opt/kandi-arch-adapter.py renderer "$p" "$p" && '
        "find /opt/blender-5.3.1-linux-x64 -type f -name 'kernel_sm_86.cubin*' | grep .")
    # Official release artifact from Dao-AILab, exact Torch/CUDA/ABI/Python
    # combination. No source build, no community replacement.
    .run_commands(
        "set -eu; w=flash_attn-2.8.3.post1+cu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl; "
        'curl -fLsS --retry 2 --max-time 180 "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/$w" -o "/tmp/$w"; '
        'echo "f87164bb919f5597cb94f7485196be6ac7842b71d7bf8e9f8e9133b9045ab5ea  /tmp/$w" | sha256sum -c -; '
        'mv "/tmp/$w" /opt/kandi-wheels/; python -m pip install --no-deps "/opt/kandi-wheels/$w"; '
        'cd /opt/kandi-wheels; sha256sum "$w" >> SHA256SUMS; python -m pip check'))
engine89=pkg(native89.env({"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","PYTORCH_CUDA_ALLOC_CONF":"expandable_segments:True",
    "BLENDER_PATH":"/opt/blender-5.3.1-linux-x64/blender","OMP_NUM_THREADS":"4",
    "TRITON_CACHE_DIR":"/data/kandinsky3d/triton/"+cache_keys("L40S")[0],
    "KANDINSKY3D_DIT_FLASH_BACKEND":"fa2","KANDINSKY3D_VAE_FLASH_BACKEND":"fa2"}))


@prep.function(image=cheap,cpu=2,memory=(2048,8192),timeout=1800,startup_timeout=120,volumes={"/data":vol},
               secrets=[modal.Secret.from_name("huggingface-secret")],**shared)
def weights(mode,gpu_name='RTX-PRO-6000',optimization='baseline'):
    from .stage import prepare
    from .contracts import plan
    prepare(mode,vol.commit)
    return plan(mode,gpu_name,optimization)


@public.function(image=cheap,cpu=2,memory=(2048,8192),timeout=1800,startup_timeout=120,volumes={"/data":vol},**shared)
def public_tex(gpu_name='RTX-PRO-6000',optimization='baseline'):
    from .stage import prepare
    from .contracts import plan
    prepare("tex",vol.commit)
    return plan("tex",gpu_name,optimization)


@abi.function(image=engine,cpu=2,memory=(4096,8192),timeout=120,startup_timeout=150,volumes={"/data":vol},**shared)
def ready(mode,optimization="baseline"):
    return _ready(mode,"RTX-PRO-6000",optimization)

@abi_l40s.function(image=engine89,cpu=2,memory=(4096,8192),timeout=120,startup_timeout=150,volumes={"/data":vol},**shared)
def ready_l40s(mode,optimization="baseline"):
    return _ready(mode,"L40S",optimization)

def _ready(mode,gpu_name,optimization):
    from importlib import metadata
    import subprocess
    import torch
    from .stage import require_ready
    require_ready(mode)
    from .contracts import plan
    plan(mode,gpu_name,optimization)
    spec=gpu_profile(gpu_name)
    wheelvers=metadata.version("kandinsky3d-ops")
    expected=f"0.1.5+torch271.cu128.abi{int(torch._C._GLIBCXX_USE_CXX11_ABI)}.sm{spec['sm']}"
    if wheelvers!=expected: raise RuntimeError(f"wheel ABI {wheelvers} != {expected}")
    subprocess.run(["sha256sum","-c","SHA256SUMS"],cwd="/opt/kandi-wheels",check=True)
    # Real Python extension linking is checked before the first paid GPU.
    # FlexGEMM's autotuner needs a CUDA device; its actual CUDA calls are
    # verified on GPU, not emulated on CPU.
    import libmesh, libsparse, librope, librepair_ops
    from kandinsky3d import Kandinsky3DGeometryPipeline, Kandinsky3DTexturePipeline
    from .contracts import check_node_source
    check_node_source(Path("/opt/Kandinsky3D/comfyui/__init__.py").read_text())
    # Comfy Kitchen's Triton autotuner requires an actual CUDA driver even
    # under --cpu. Do not stub the driver: check the native/ELF ABI here,
    # and execute the real node schemas/kernels as the first GPU gate.
    elf_files=[Path(m.__file__) for m in (libmesh,libsparse,librope,librepair_ops)]
    fg=metadata.distribution("flex-gemm")
    flex_files=[fg.locate_file(f) for f in fg.files or () if str(f).endswith(".so")]
    if len(flex_files)!=1: raise RuntimeError("FlexGEMM CUDA module missing")
    elf_files.extend(flex_files)
    for path in elf_files:
        header=subprocess.check_output(["readelf","-h",str(path)],text=True,timeout=5)
        if "ELF64" not in header or "X86-64" not in header:
            raise RuntimeError(f"wrong ELF machine: {path}")
        cubins=subprocess.check_output(["cuobjdump","--list-elf",str(path)],text=True,timeout=10)
        if f"sm_{spec['sm']}" not in cubins: raise RuntimeError(f"missing SM{spec['sm']} cubin in {path}")
    fa2=None
    if gpu_name=="L40S":
        import flash_attn, flash_attn_2_cuda
        fa2=metadata.version("flash-attn")
        if not fa2.startswith("2.8.3.post1") or not torch._C._GLIBCXX_USE_CXX11_ABI:
            raise RuntimeError("unexpected official FlashAttention wheel/ABI")
        cubins=subprocess.check_output(["cuobjdump","--list-elf",flash_attn_2_cuda.__file__],text=True,timeout=30)
        if not any(f"sm_{arch}" in cubins for arch in ("80","86","89")):
            raise RuntimeError("FlashAttention wheel has no Ada-compatible cubin")
    # Verify the new renderer and non-blank AOVs on CPU using actual Linux
    # binaries before a separately approved GPU attempt. This does not certify
    # CUDA compatibility, which is still checked in the GPU worker.
    import numpy as np
    import trimesh
    import tempfile
    from kandinsky3d.rendering import blender as bridge
    from .render_control import guarded_renderer, validate_conditioning
    executable="/opt/blender-5.3.1-linux-x64/blender"
    release=subprocess.check_output([executable,"--version"],text=True,timeout=10).splitlines()[0]
    if release!="Blender 5.3.1": raise RuntimeError(f"wrong Blender release: {release}")
    if not list(Path(executable).parent.rglob(f"kernel_sm_{spec['blender_sm']}.cubin*")):
        raise RuntimeError("Blender compatible precompiled kernel missing")
    os.environ["KANDI_RENDER_DEVICE"]="CPU"
    with tempfile.TemporaryDirectory() as tmp,guarded_renderer(bridge):
        box=trimesh.creation.box()
        box.visual=trimesh.visual.texture.TextureVisuals(uv=np.zeros((len(box.vertices),2)))
        renderer_gate=validate_conditioning(bridge.render_six_view(
            box,tmp,blender_path=executable,resolution=32,timeout_seconds=30),32,fixture=True)
    cpu_overlap_gate=None
    if optimization=="cpu-overlap":
        from .cpu_stage import verify_candidate_cpu
        with guarded_renderer(bridge):
            cpu_overlap_gate=verify_candidate_cpu(bridge,executable)
    return {"ops":wheelvers,"torch":str(torch.__version__),"sdk":modal.__version__,
            "cpu_overlap_gate":cpu_overlap_gate,
            "gpu":gpu_name,"expected_sm":spec["sm"],"optimization":optimization,"flash_attn":fa2,
            "native_imports":4,"pipeline_imports":2,f"native_sm{spec['sm']}_elfs":5,
            "wheel_manifest":Path("/opt/kandi-wheels/SHA256SUMS").read_text(),
            "comfy_source_contracts":2,"comfy_runtime_schema":"GPU-only - not yet validated",
            "renderer_cpu":renderer_gate,"renderer":release,"renderer_cuda":"not yet validated"}


@gpu.function(image=engine,cpu=4,memory=(16384,65536),timeout=GPU_TIMEOUT,startup_timeout=150,
              gpu="RTX-PRO-6000",volumes={"/data":vol},**shared)
def infer(mode,image,mesh,run_id,seed,optimization="baseline",reproducible=False):
    return _infer(mode,image,mesh,run_id,seed,"RTX-PRO-6000",optimization,reproducible)

@gpu_l40s.function(image=engine89,cpu=4,memory=(16384,65536),timeout=GPU_TIMEOUT,startup_timeout=150,
                   gpu="L40S",volumes={"/data":vol},**shared)
def infer_l40s(mode,image,mesh,run_id,seed,optimization="baseline",reproducible=False):
    return _infer(mode,image,mesh,run_id,seed,"L40S",optimization,reproducible)

def _infer(mode,image,mesh,run_id,seed,gpu_name,optimization,reproducible):
    import re
    from .worker import run
    if not re.fullmatch("[a-f0-9]{32}",run_id): raise ValueError("invalid run ID")
    return run(mode,image,mesh,run_id,seed,vol.commit,gpu_name=gpu_name,optimization=optimization,reproducible=reproducible)


def select_gpu(name):
    return {"RTX-PRO-6000":(abi,ready,gpu,infer),"L40S":(abi_l40s,ready_l40s,gpu_l40s,infer_l40s)}[name]


# An account-scoped explicit diagnostic reuses the already CPU/GPU-tested
# immutable SM89 base. No fallback to rebuilding native layers if ID lookup
# fails. Ordinary model Apps retain their portable declarative recipes.
def prepare_color(image,mesh,prep_id,source_commit):
    from .fixed_color import check_source_contract,prepare_diagnostic,fixed_inputs
    from .stage import ROOT
    fixed_inputs(image,mesh)
    check_source_contract("/opt/Kandinsky3D/kandinsky3d/pipelines/kandinsky3d_texture/pipeline_kandinsky3d_texture.py")
    gate=_ready("tex","L40S","cpu-overlap")
    return prepare_diagnostic(image,mesh,prep_id,source_commit,gate,ROOT,vol.commit)


def infer_color(image,mesh,prep_id,prep_receipt_sha,run_id,source_commit):
    from .fixed_color import run_diagnostic
    from .stage import ROOT
    return run_diagnostic(image,mesh,prep_id,prep_receipt_sha,run_id,source_commit,ROOT,vol)


def fixed_color_apps(base_image_id):
    """Define one source-only child image; never allocate compute here."""
    from .fixed_color import BASE_IMAGE_ID,CPU_TIMEOUT,GPU_TIMEOUT,STARTUP_TIMEOUT
    if base_image_id!=BASE_IMAGE_ID:
        raise ValueError("unverified fixed-color SM89 base image")
    base=modal.Image.from_id(base_image_id)
    if base.object_id!=BASE_IMAGE_ID:
        raise RuntimeError("base image identity mismatch")
    image=base.add_local_dir(HERE,"/root/kandinsky3d_lane",copy=True,
                             ignore=["**/__pycache__/**","**/*.pyc"])
    color_abi=modal.App("kandi-fixed-color-cpu")
    color_gpu=modal.App("kandi-fixed-color-l40s")
    prepare=color_abi.function(image=image,cpu=4,memory=(8192,32768),timeout=CPU_TIMEOUT,startup_timeout=STARTUP_TIMEOUT,
                               volumes={"/data":vol},**shared)(prepare_color)
    infer=color_gpu.function(image=image,cpu=4,memory=(16384,65536),timeout=GPU_TIMEOUT,startup_timeout=STARTUP_TIMEOUT,
                             gpu="L40S",volumes={"/data":vol},**shared)(infer_color)
    return color_abi,prepare,color_gpu,infer,image
