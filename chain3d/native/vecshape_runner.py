"""Isolated official VecShape pipeline with baseline and strict CUDA residency."""
from pathlib import Path
import argparse
from contextlib import contextmanager
import json
import os
import subprocess
import sys
import time

VECSHAPE_SOURCE = "d92b1cb522ff1b5979ffd671cdbc343807f21bc4"
VECSHAPE_DEFAULTS = {"num_latents":4096,"steps":50,"guidance_scale":5.0,"training_timesteps":1000}
VECSHAPE_GRID = {"resolution":512,"min_resolution":63,"tiles_per_axis":4,"query_budget":10000,"spatial_bins":6,"bounds":1.01,"band_width":0.95,"iso_level":0.0}
SOURCE_ROOT = "/opt/vecshape-src"
DEPS_ROOT = "/opt/vecshape-deps"

def install_commands():
    return [
      "git init /opt/vecshape-src && cd /opt/vecshape-src && git remote add origin https://github.com/DreamTechAI/VecShape.git && "
      f"git fetch --depth 1 origin {VECSHAPE_SOURCE} && git checkout --detach FETCH_HEAD && test $(git rev-parse HEAD) = {VECSHAPE_SOURCE}",
      # Isolate version conflicts (WanGP requires Transformers 4.54, scikit-image >=0.26).
      # Reuse the same precompiled torch/torchvision/FlashAttention ABI.
      "uv pip install --target /opt/vecshape-deps --only-binary=:all: --no-deps "
      "transformers==4.57.6 tokenizers==0.22.2 scikit-image==0.25.2 "
      "trimesh==4.9.0 pyfqmr==0.5.0 kornia==0.8.2 kornia-rs==0.1.10 "
      "opencv-python-headless==4.12.0.88",
    ]

def _child_command(args):
    env=os.environ.copy()
    env["PYTHONPATH"]=DEPS_ROOT+":"+SOURCE_ROOT
    env.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    return [sys.executable,"/opt/vecshape_runner.py",*map(str,args)],env

def run_child(args):
    cmd,env=_child_command(args)
    subprocess.run(cmd,env=env,check=True)

def begin_child(args):
    """Start resident worker; closing stdin releases its CUDA models."""
    if not args or args[0]!="resident":
        raise ValueError("begin_child requires resident phase")
    cmd,env=_child_command(args)
    return subprocess.Popen(cmd,env=env,stdin=subprocess.PIPE)

def tensor_bytes(module, *, cuda=False):
    dtypes={}
    counts={"parameter_bytes":0,"buffer_bytes":0}
    for kind,tensors in (("parameter",module.parameters()),("buffer",module.buffers())):
        for tensor in tensors:
            if cuda and (tensor.device.type!="cuda" or tensor.device.index!=0 or getattr(tensor,"is_quantized",False)
                         or getattr(tensor,"_mm_mapped",False) or hasattr(tensor,"get_quantized_subtensors")):
                raise RuntimeError(f"VecShape non-CUDA tensor {tensor.device}")
            size=tensor.numel()*tensor.element_size()
            counts[kind+"_bytes"]+=size
            dtype=str(tensor.dtype)
            dtypes[dtype]=dtypes.get(dtype,0)+size
    if not counts["parameter_bytes"]:
        raise RuntimeError("VecShape empty model")
    return {**counts,"dtypes":dtypes}

def resident_weights(groups):
    result={name:tensor_bytes(module,cuda=True) for name,module in groups.items()}
    return {"modules":result,"total_bytes":sum(x["parameter_bytes"]+x["buffer_bytes"] for x in result.values())}

@contextmanager
def resident_pipeline(pipeline,torch):
    # Keep pinned upstream autocast exactly, but never move a model to CPU.
    from vecshape import pipeline as upstream
    from vecshape.models.image_encoder import DINOv2FeatureExtractor
    pipeline.image_encoder=DINOv2FeatureExtractor(
        pipeline.vision["model"],pipeline.vision.get("revision"),pipeline.vision["image_size"],pipeline.local_files_only)
    groups={"dit":pipeline.dit,"image_encoder":pipeline.image_encoder,"decoder":pipeline.decoder}
    for module in groups.values():
        module.to(pipeline.device)
    torch.cuda.synchronize()
    resident_weights(groups)
    original=upstream._active
    @contextmanager
    def active(module,device):
        if device!=pipeline.device:
            raise RuntimeError("VecShape resident device changed")
        if any(t.device!=device for t in (*module.parameters(),*module.buffers())):
            raise RuntimeError("VecShape active module left resident CUDA")
        with torch.autocast("cuda",torch.float16,cache_enabled=False):
            yield
    upstream._active=active
    try:
        yield groups
    finally:
        upstream._active=original

def write_binary_ply(mesh,path):
    """Match native OBJ reader's referenced vertex order and triangle winding.

    VecShape Marching Cubes emits float32; its OBJ exporter uses 9 significant
    digits and native WanGP reads float32. Reject higher-precision input.
    """
    import numpy as np
    vertices=np.asarray(mesh.vertices)
    faces=np.asarray(mesh.faces)
    if vertices.ndim!=2 or vertices.shape[1]!=3 or faces.ndim!=2 or faces.shape[1]!=3 or not len(faces):
        raise ValueError("Expected triangle mesh")
    v32=vertices.astype("<f4")
    if not np.isfinite(vertices).all() or not np.equal(vertices,v32).all():
        raise ValueError("VecShape vertices must round-trip float32 without loss")
    if not np.issubdtype(faces.dtype,np.integer) or faces.min()<0 or faces.max()>=len(vertices):
        raise ValueError("Invalid triangle index")
    used=np.unique(faces)
    if len(used)>np.iinfo(np.int32).max:
        raise ValueError("Too many referenced vertices")
    v32=np.ascontiguousarray(v32[used])
    records=np.empty(len(faces),dtype=[("count","u1"),("indices","<i4",(3,))])
    records["count"]=3
    records["indices"]=np.searchsorted(used,faces)
    header=("ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(v32)}\nproperty float x\nproperty float y\nproperty float z\n"
            f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
    with Path(path).open("wb") as stream:
        stream.write(header.encode("ascii"))
        v32.tofile(stream)
        records.tofile(stream)
    return {"format":"ply_binary_little_endian","faces":len(faces),"vertices":len(v32),
            "bytes":Path(path).stat().st_size}

def handoff_gate():
    """CPU gate comparing the two actual pinned mesh readers."""
    import tempfile
    import numpy as np
    import torch
    from vecshape.utils.mesh import Mesh
    sys.path.insert(0,"/opt/wangp-src")
    from shared.mesh3d.formats import read_obj,read_ply
    vertices=np.array([[0.1,-0.2,0.],[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.],[99.,99.,99.],[0.,1.,0.]],np.float32)
    faces=np.array([[3,0,2],[3,5,0],[2,1,3]],np.int32)
    mesh=Mesh(vertices.astype(np.float64),faces)
    with tempfile.TemporaryDirectory() as td:
        obj=Path(td)/"original.obj"; ply=Path(td)/"binary.ply"
        mesh.save_obj(obj)
        stats=write_binary_ply(mesh,ply)
        old,new=read_obj(obj),read_ply(ply)
        if not torch.equal(old.vertices,new.vertices) or not torch.equal(old.faces,new.faces):
            raise RuntimeError("Binary PLY handoff differs from native OBJ")
        if not torch.equal(new.vertices[new.faces],torch.from_numpy(vertices[faces])):
            raise RuntimeError("Binary PLY changed triangle geometry or winding")
        return {**stats,"topology_exact":True,"coordinates_exact":True,"winding_exact":True,"triangle_corners_exact":True}

def mapped_nvml_process(entries, nspid, local_pid):
    """Kernel-reported outer->inner namespace chain only, never a guessed PID."""
    if len(nspid)<=1 or nspid[-1]!=local_pid or nspid[0]==local_pid:
        return {"status":"unavailable","reason":"No outer PID mapping in procfs","nspid":nspid}
    matches=[entry for entry in entries if entry.pid==nspid[0]]
    if len(matches)!=1:
        return {"status":"unavailable","reason":"Mapped outer PID not uniquely present in NVML","nspid":nspid}
    entry=matches[0]
    used=entry.usedGpuMemory
    if not isinstance(used,int) or used<=0 or used>=2**64-1:
        return {"status":"unavailable","reason":"NVML process memory unavailable","nspid":nspid}
    return {"status":"measured","nvml_pid":entry.pid,"used_gpu_bytes":used,"nspid":nspid}


def process_gpu_memory():
    import pynvml
    nspid=[]
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("NSpid:"):
                nspid=list(map(int,line.split()[1:]))
                break
    except OSError:
        pass
    pynvml.nvmlInit()
    try:
        handle=pynvml.nvmlDeviceGetHandleByIndex(0)
        try:
            entries=pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
        except pynvml.NVMLError:
            return {"status":"unavailable","reason":"NVML process listing unavailable","nspid":nspid}
        return mapped_nvml_process(entries,nspid,os.getpid())
    finally:
        pynvml.nvmlShutdown()


def residency_probe(groups,torch,nonce):
    from resident_3d import cuda_identity,driver_memory
    torch.cuda.synchronize()
    return {"nonce":nonce,"worker_pid":os.getpid(),"parent_pid":os.getppid(),"resident":resident_weights(groups),
            "cuda":{"allocator_backend":torch.cuda.get_allocator_backend(),
                    "allocated_bytes":torch.cuda.memory_allocated(0),"reserved_bytes":torch.cuda.memory_reserved(0),
                    "identity":cuda_identity(torch),"driver":driver_memory()},
            "process_gpu_memory":process_gpu_memory()}


def wait_release(groups,torch,receipt_path,timeout=1500):
    # Parent sends a fresh nonce after each phase, or closes stdin to release.
    import select
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if not select.select([sys.stdin.buffer],[],[],max(0,deadline-time.monotonic()))[0]:
            break
        line=sys.stdin.buffer.readline(128)
        if not line: return
        command,_,nonce=line.decode("ascii").strip().partition(" ")
        if command!="probe" or len(nonce)!=32 or any(x not in "0123456789abcdef" for x in nonce):
            raise RuntimeError("Invalid resident worker probe")
        target=receipt_path.with_suffix(".probe.json")
        result=residency_probe(groups,torch,nonce)
        temp=target.with_suffix(".tmp"); temp.write_text(json.dumps(result)); temp.replace(target)
    raise TimeoutError("VecShape resident worker release timeout")


def verify_config(weights):
    index=json.loads((weights/"model_index.json").read_text())
    if index["sampling"]!=VECSHAPE_DEFAULTS:
        raise RuntimeError("VecShape official sampling config mismatch")
    if index["conditioning"]!={"model":"facebook/dinov2-large","image_size":518}:
        raise RuntimeError("VecShape conditioning mismatch")
    vae=json.loads((weights/"vae_decoder/config.json").read_text())
    if vae["mesh"]!=VECSHAPE_GRID:
        raise RuntimeError("VecShape official decoder config mismatch")
    return index

def main():
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("preflight","gpu","resident"))
    p.add_argument("weights",type=Path)
    p.add_argument("dinov2",type=Path)
    p.add_argument("reference",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("receipt",type=Path)
    p.add_argument("--extra-reference",type=Path,action="append",default=[])
    args=p.parse_args()
    import importlib.metadata as md
    import torch
    import numpy as np
    from PIL import Image
    import cv2
    from transformers import AutoConfig,AutoModel
    from skimage.measure import marching_cubes
    import trimesh, pyfqmr, kornia
    from vecshape import VecShapePipeline
    from vecshape.models import VecSetDiT,ShapeVAEDecoder
    from vecshape.utils.image import prepare_image
    from safetensors import safe_open
    if subprocess.check_output(["git","-C",SOURCE_ROOT,"rev-parse","HEAD"],text=True).strip()!=VECSHAPE_SOURCE:
        raise RuntimeError("VecShape source mismatch")
    index=verify_config(args.weights)
    versions={n:md.version(n) for n in ("torch","torchvision","flash-attn","transformers","tokenizers","scikit-image","trimesh","pyfqmr","kornia","opencv-python-headless")}
    receipt={"source":VECSHAPE_SOURCE,"sampling":index["sampling"],"grid":VECSHAPE_GRID,"versions":versions,
             "precision":"official DiT FP16 linear / original norm&decoder / CUDA FP16 autocast",
             "target_faces":None,"seed":42}
    if args.phase=="preflight":
        if torch.cuda.is_available(): raise RuntimeError("Expected CPU-only gate")
        # Exact checkpoint key and shape validation, without allocating the model's tensors.
        checks={}
        logical={}
        for name,cls,cfg in (
            ("dit",VecSetDiT,json.loads((args.weights/"dit/config.json").read_text())),
            ("vae_decoder",ShapeVAEDecoder,json.loads((args.weights/"vae_decoder/config.json").read_text())["architecture"]),
        ):
            with torch.device("meta"): m=cls(**cfg)
            expected=m.state_dict()
            with safe_open(args.weights/name/"model.safetensors",framework="pt",device="cpu") as f:
                if set(f.keys())!=set(expected) or any(tuple(f.get_slice(k).get_shape())!=tuple(v.shape) for k,v in expected.items()):
                    raise RuntimeError("Official weight shapes mismatch: "+name)
                checks[name]={"tensors":len(expected),"dtypes":sorted(set(f.get_slice(k).get_dtype() for k in expected))}
            if name=="dit":
                for module in m.modules():
                    if isinstance(module,torch.nn.Linear):
                        module.half()
            logical["decoder" if name=="vae_decoder" else name]=tensor_bytes(m)
        config=AutoConfig.from_pretrained(args.dinov2,local_files_only=True)
        with torch.device("meta"): model=AutoModel.from_config(config)
        logical["image_encoder"]=tensor_bytes(model)
        with safe_open(args.dinov2/"model.safetensors",framework="pt",device="cpu") as f:
            if not len(f.keys()): raise RuntimeError("DINOv2 weights empty")
        def no_rembg(_): raise RuntimeError("RGBA must bypass remover")
        image_checks=[]
        for source in [args.reference,*args.extra_reference]:
            with Image.open(source) as image:
                if image.mode!="RGBA": raise RuntimeError("RGBA reference required")
                pixels=prepare_image(image,"cpu",index["conditioning"],no_rembg)
                if tuple(pixels.shape)!=(1,3,1024,1024): raise RuntimeError("Unexpected reference preprocessing")
                if not torch.isfinite(pixels).all(): raise RuntimeError("Invalid reference preprocessing")
                import hashlib
                image_checks.append({"sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"size":list(image.size)})
        receipt["input_checks"]=image_checks
        receipt.update(status="passed",checkpoint_headers=checks,encoder_model_type=config.model_type,
                       gpu_tested=False,binary_handoff=handoff_gate(),logical_weight_bytes=logical)
    else:
        if torch.cuda.get_device_capability(0)!=(12,0): raise RuntimeError("Expected SM120")
        # Validate the actual native FlashAttention wheel prior to full work.
        from flash_attn import flash_attn_func
        q=torch.zeros((1,4,1,64),device="cuda",dtype=torch.float16)
        if not torch.isfinite(flash_attn_func(q,q,q)).all(): raise RuntimeError("FlashAttention CUDA smoke failed")
        torch.cuda.synchronize()
        start=time.perf_counter()
        pipeline=VecShapePipeline.from_pretrained(args.weights,local_files_only=True).to("cuda")
        # Only the pinned DINOv2 file location changes, not its architecture or weights.
        pipeline.vision={**pipeline.vision,"model":str(args.dinov2)}
        from contextlib import nullcontext
        context=resident_pipeline(pipeline,torch) if args.phase=="resident" else nullcontext()
        stage_times={}
        def time_method(obj,name):
            old=getattr(obj,name)
            def wrap(*a,**kw):
                torch.cuda.synchronize(); t=time.perf_counter()
                result=old(*a,**kw)
                torch.cuda.synchronize(); stage_times[name]=time.perf_counter()-t
                return result
            setattr(obj,name,wrap)
        time_method(pipeline.grid,"sample")
        time_method(pipeline.grid,"extract")
        with context as groups:
            receipt["load_seconds"]=time.perf_counter()-start
            before=resident_weights(groups) if groups is not None else None
            begin=time.perf_counter()
            infer_started=time.monotonic()
            mesh=pipeline(image=str(args.reference),seed=42)
            torch.cuda.synchronize()
            infer_done=time.monotonic()
            if not np.isfinite(mesh.vertices).all() or not len(mesh.faces): raise RuntimeError("Invalid VecShape output")
            receipt.update(status="passed",seconds=time.perf_counter()-begin,faces=len(mesh.faces),vertices=len(mesh.vertices),
                           bounds=[mesh.vertices.min(0).tolist(),mesh.vertices.max(0).tolist()],phase_seconds=stage_times)
            begin_export=time.perf_counter()
            if groups is not None:
                after=resident_weights(groups)
                if before!=after:
                    raise RuntimeError("VecShape resident model layout changed")
                receipt.update(inference_monotonic=[infer_started,infer_done],resident=after,handoff=write_binary_ply(mesh,args.output),worker_pid=os.getpid())
                # Free only idle activation cache, not any model tensor.
                torch.cuda.empty_cache()
                proof=residency_probe(groups,torch,None)
                receipt["cuda"]=proof["cuda"]; receipt["process_gpu_memory"]=proof["process_gpu_memory"]
            else:
                mesh.save_obj(args.output)
            receipt["export_seconds"]=time.perf_counter()-begin_export
            if groups is not None:
                publish_receipt(args.receipt,receipt)
                wait_release(groups,torch,args.receipt)
                return
    publish_receipt(args.receipt,receipt)

def publish_receipt(path,receipt):
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(receipt))
    temp.replace(path)
    print("VECSHAPE "+json.dumps(receipt),flush=True)

if __name__=="__main__":main()
